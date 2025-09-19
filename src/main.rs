// Cargo.toml
// [dependencies]
// burn = { version = "0.18", features = ["train", "ndarray"] }
// burn-dataset = "0.18"

use burn::backend::Wgpu;
use burn::backend::ndarray::NdArrayDevice;
use burn::backend::wgpu::WgpuDevice;
use burn::{
    backend::{autodiff::Autodiff, ndarray::NdArray},
    data::dataloader::{DataLoaderBuilder, batcher::Batcher},
    nn::{
        LeakyRelu, LeakyReluConfig, Linear, LinearConfig, loss::CrossEntropyLoss,
        loss::CrossEntropyLossConfig,
    },
    prelude::*,
    record::CompactRecorder,
    tensor::{
        self, Int,
        backend::{AutodiffBackend, Backend},
        linalg::l2_norm,
    },
    train::{
        ClassificationOutput, LearnerBuilder, TrainOutput, TrainStep, ValidStep,
        metric::{AccuracyMetric, LossMetric},
    },
};

use burn_dataset::vision::{MnistDataset, MnistItem};

// ------------------------------
// Backend: Autodiff over wgpu
// ------------------------------
type B = Autodiff<Wgpu>;

// ------------------------------
// Config and Model
// ------------------------------
#[derive(Config)]
pub struct ARNNConfig {
    state_size: usize,   // latent width d
    input_size: usize,   // input width n (784 for MNIST)
    cmp_size: usize,     // comparison channels m
    num_classes: usize,  // 10 for MNIST
    refine_steps: usize, // iterations per forward
    alpha: f32,          // step scale
    eps: f32,            // numerical epsilon for cosine
}

#[derive(Module, Debug)]
pub struct ARNN<B: Backend> {
    // state-conditioned encoders and value direction
    q_net: Linear<B>, // state -> [m * d]
    k_net: Linear<B>, // state -> [m * n]
    v_net: Linear<B>, // state -> [d]
    head: Linear<B>,  // state -> logits [num_classes]
    act: LeakyRelu,

    // hyper-params
    state_size: usize,
    input_size: usize,
    cmp_size: usize,
    refine_steps: usize,
    alpha: f32,
    eps: f32,

    // loss stored once (optionally weighted)
    loss: CrossEntropyLoss<B>,
}

impl ARNNConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> ARNN<B> {
        ARNN {
            q_net: LinearConfig::new(self.state_size, self.cmp_size * self.state_size).init(device),
            k_net: LinearConfig::new(self.state_size, self.cmp_size * self.input_size).init(device),
            v_net: LinearConfig::new(self.state_size, self.state_size).init(device),
            head: LinearConfig::new(self.state_size, self.num_classes).init(device),
            act: LeakyReluConfig::new().init(),

            state_size: self.state_size,
            input_size: self.input_size,
            cmp_size: self.cmp_size,
            refine_steps: self.refine_steps,
            alpha: self.alpha,
            eps: self.eps,

            loss: CrossEntropyLossConfig::new().init(device), // stored CE (unweighted by default)
        }
    }
}

impl<B: Backend> ARNN<B> {
    /// One refinement step over a batch.
    /// x: [b, n], s: [b, d]  →  s⁺: [b, d]
    fn forward_step(&self, x: Tensor<B, 2>, s: Tensor<B, 2>) -> Tensor<B, 2> {
        let b = s.dims()[0];
        let d = self.state_size;
        let n = self.input_size;
        let m = self.cmp_size;

        let q = self
            .act
            .forward(self.q_net.forward(s.clone()))
            .reshape([b, m, d]); // [b,m,d]
        let k = self
            .act
            .forward(self.k_net.forward(s.clone()))
            .reshape([b, m, n]); // [b,m,n]
        let v = self.act.forward(self.v_net.forward(s.clone())); // [b,d]

        // Expand batch-wise
        let s_exp = s.clone().unsqueeze_dim(2); // [b,d,1]
        let x_exp = x.clone().unsqueeze_dim(2); // [b,n,1]

        // Reduce last dim, then DROP it to get [b,m]
        let q_res: Tensor<B, 2> = (q.matmul(s_exp)).sum_dim(2).squeeze(2); // [b,m]
        let k_res = (k.matmul(x_exp)).sum_dim(2).squeeze(2); // [b,m]

        // Norms over m dimension → [b]
        let eps = self.eps;
        let qn: Tensor<B, 1> = l2_norm(q_res.clone(), 1).squeeze(1) + eps; // [b]
        let kn = l2_norm(k_res.clone(), 1).squeeze(1) + eps; // [b]

        // Dot over m → [b]
        let dot = (q_res * k_res).sum_dim(1).squeeze(1); // [b]

        // Cosine gate → [b] then expand to [b,1]
        let r = dot / (qn * kn); // [b]
        let r_exp = r.unsqueeze_dim(1); // [b,1]

        // Update → [b,d]
        s + v * r_exp * self.alpha
    }

    /// Batched forward that the trainer uses: [b, n] -> logits [b, num_classes].
    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let b = x.dims()[0];
        let mut s: Tensor<B, 2> = Tensor::random(
            [b, self.state_size],
            tensor::Distribution::Normal(0.0, 1e-3),
            &x.device(),
        );

        let k: usize = 4;

        for t in 0..self.refine_steps {
            s = self.forward_step(x.clone(), s);

            if t + 1 < self.refine_steps && (self.refine_steps - (t + 1)) % k == 0 {
                //s = s.detach(); // <-- breaks the tape to avoid giant graphs
            }
        }
        self.head.forward(s)
    }

    /// Docs-style helper: returns ClassificationOutput (loss + logits + targets).
    pub fn forward_classification(
        &self,
        x: Tensor<B, 2>,            // [b, n]
        targets: Tensor<B, 1, Int>, // [b] class indices
    ) -> ClassificationOutput<B> {
        let logits = self.forward(x);
        let loss = self.loss.forward(logits.clone(), targets.clone());
        ClassificationOutput::new(loss, logits, targets)
    }
}

// ------------------------------
// Batch + Batcher (MNIST)
// ------------------------------
#[derive(Clone, Debug)]
pub struct MnistBatch<B: Backend> {
    pub images: Tensor<B, 2>,       // [b, 784]
    pub targets: Tensor<B, 1, Int>, // [b]
}

#[derive(Clone, Debug)]
pub struct MnistBatcher;

impl<B: Backend> Batcher<B, MnistItem, MnistBatch<B>> for MnistBatcher {
    fn batch(&self, items: Vec<MnistItem>, device: &B::Device) -> MnistBatch<B> {
        let b = items.len();
        let mut xs: Vec<f32> = Vec::with_capacity(b * 28 * 28);
        let mut ys: Vec<i64> = Vec::with_capacity(b);
        for it in items {
            xs.extend(
                it.image
                    .iter()
                    .map(|r| r.iter().map(|&p| (p as f32) / 255.0))
                    .into_iter()
                    .flatten(),
            );
            ys.push(it.label as i64);
        }
        let images = Tensor::<B, 1>::from_floats(xs.as_slice(), device)
            .reshape([b, 28 * 28])
            .no_grad();
        let targets = Tensor::<B, 1, Int>::from_ints(ys.as_slice(), device).no_grad();
        MnistBatch { images, targets }
    }
}

// ------------------------------
// Train / Valid steps (docs style)
// ------------------------------
impl<B: AutodiffBackend> TrainStep<MnistBatch<B>, ClassificationOutput<B>> for ARNN<B> {
    fn step(&self, batch: MnistBatch<B>) -> TrainOutput<ClassificationOutput<B>> {
        let item = self.forward_classification(batch.images, batch.targets);
        // backward on the loss, return grads + item
        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl<B: Backend> ValidStep<MnistBatch<B>, ClassificationOutput<B>> for ARNN<B> {
    fn step(&self, batch: MnistBatch<B>) -> ClassificationOutput<B> {
        self.forward_classification(batch.images, batch.targets)
    }
}

// ------------------------------
// Main: datasets, learner, fit
// ------------------------------
fn main() {
    if std::fs::exists("artifacts").expect("Could not read artifacts directory") {
        std::fs::remove_dir_all("artifacts").expect("Failed to clear artifacts directory");
    }

    // Device / seed
    let device = WgpuDevice::default();
    let seed = 42;
    B::seed(seed);

    // Data loaders
    let batch_size = 256;
    let train_loader = DataLoaderBuilder::new(MnistBatcher)
        .batch_size(batch_size)
        .shuffle(seed)
        .num_workers(10)
        .build(MnistDataset::train());

    let valid_loader = DataLoaderBuilder::new(MnistBatcher)
        .batch_size(batch_size)
        .shuffle(seed)
        .num_workers(1)
        .build(MnistDataset::test());

    // Model
    let cfg = ARNNConfig {
        state_size: 64,
        input_size: 28 * 28,
        cmp_size: 16,
        num_classes: 10,
        refine_steps: 15, // feel free to anneal 4→6→8
        alpha: 0.5,
        eps: 1e-8,
    };

    let model: ARNN<B> = cfg.init(&device);

    // Learner
    let learner = LearnerBuilder::new("artifacts") // logs/checkpoints dir
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .devices(vec![device.clone()])
        .num_epochs(500)
        .summary()
        .build(
            model,
            burn::optim::AdamWConfig::new().init(),
            1e-3, // learning rate
        );

    // Train → save
    let trained = learner.fit(train_loader, valid_loader);
    trained
        .save_file(format!("artifacts/arnn-{}", seed), &CompactRecorder::new())
        .unwrap();
}
