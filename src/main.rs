// Cargo.toml
// [dependencies]
// burn = { version = "0.18", features = ["train", "ndarray"] }
// burn-dataset = "0.18"

use burn::backend::ndarray::NdArrayDevice;
use burn::{
    backend::{autodiff::Autodiff, ndarray::NdArray},
    data::dataloader::{BatchDataLoader, DataLoaderBuilder},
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

// ------------------------------
// Backend: Autodiff over NdArray
// ------------------------------
type B = Autodiff<NdArray>;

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
pub struct ARNN<Bk: Backend> {
    // state-conditioned encoders and value direction
    q_net: Linear<Bk>, // state -> [m * d]
    k_net: Linear<Bk>, // state -> [m * n]
    v_net: Linear<Bk>, // state -> [d]
    head: Linear<Bk>,  // state -> logits [num_classes]
    act: LeakyRelu,

    // hyper-params
    state_size: usize,
    input_size: usize,
    cmp_size: usize,
    refine_steps: usize,
    alpha: f32,
    eps: f32,

    // loss stored once (optionally weighted)
    loss: CrossEntropyLoss<Bk>,
}

impl ARNNConfig {
    pub fn init<Bk: Backend>(&self, device: &Bk::Device) -> ARNN<Bk> {
        // Optional class weights tensor
        let loss_cfg = if let Some(w) = &self.class_weights {
            let w_tensor = Tensor::<Bk, 1>::from_floats(w.clone(), device);
            CrossEntropyLossConfig::new().with_weights(Some(w_tensor))
        } else {
            CrossEntropyLossConfig::new()
        };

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

            loss: loss_cfg.init(device), // stored CE (unweighted by default)
        }
    }
}

impl<Bk: Backend> ARNN<Bk> {
    /// One refinement step over a batch.
    /// x: [b, n], s: [b, d]  →  s⁺: [b, d]
    fn forward_step(&self, x: Tensor<Bk, 2>, s: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
        let b = s.dims()[0];
        let d = self.state_size;
        let n = self.input_size;
        let m = self.cmp_size;

        // Encoders
        let q = self
            .act
            .forward(self.q_net.forward(s.clone()))
            .reshape([b, m, d]); // [b,m,d]
        let k = self
            .act
            .forward(self.k_net.forward(s.clone()))
            .reshape([b, m, n]); // [b,m,n]
        let v = self.act.forward(self.v_net.forward(s.clone())); // [b,d]

        // q_res(b,m) = Σ_d q(b,m,d)*s(b,d)
        let s_exp = s.clone().reshape([b, 1, d]);
        let q_res = (q * s_exp.broadcast([b, m, d])).sum_dim(2); // [b,m]

        // k_res(b,m) = Σ_n k(b,m,n)*x(b,n)
        let x_exp = x.clone().reshape([b, 1, n]);
        let k_res = (k * x_exp.broadcast([b, m, n])).sum_dim(2); // [b,m]

        // cosine gate r(b) in [-1,1]
        let eps = self.eps;
        let qn = l2_norm(q_res.clone(), 1) + eps; // [b]
        let kn = l2_norm(k_res.clone(), 1) + eps; // [b]
        let dot = (q_res * k_res).sum_dim(1); // [b]
        let r = dot / (qn * kn); // [b]
        let r_exp = r.unsqueeze_dim(1); // [b,1]

        // residual update: s + alpha * r * v
        s + v * r_exp * self.alpha
    }

    /// Batched forward that the trainer uses: [b, n] -> logits [b, num_classes].
    pub fn forward(&self, x: Tensor<Bk, 2>) -> Tensor<Bk, 2> {
        let b = x.dims()[0];
        let mut s: Tensor<Bk, 2> = Tensor::random(
            [b, self.state_size],
            tensor::Distribution::Normal(0.0, 1e-3),
            &x.device(),
        );
        for _ in 0..self.refine_steps {
            s = self.forward_step(x.clone(), s);
        }
        self.head.forward(s)
    }

    /// Docs-style helper: returns ClassificationOutput (loss + logits + targets).
    pub fn forward_classification(
        &self,
        x: Tensor<Bk, 2>,            // [b, n]
        targets: Tensor<Bk, 1, Int>, // [b] class indices
    ) -> ClassificationOutput<Bk> {
        let logits = self.forward(x);
        let loss = self.loss.forward(logits.clone(), targets.clone());
        ClassificationOutput::new(loss, logits, targets)
    }
}

// ------------------------------
// Batch + Batcher (MNIST)
// ------------------------------
#[derive(Clone)]
pub struct MnistBatch<Bk: Backend> {
    pub images: Tensor<Bk, 2>,       // [b, 784]
    pub targets: Tensor<Bk, 1, Int>, // [b]
}

#[derive(Clone)]
pub struct MnistBatcher<Bk: Backend> {
    device: Bk::Device,
}

impl<Bk: Backend> MnistBatcher<Bk> {
    pub fn new(device: Bk::Device) -> Self {
        Self { device }
    }
}

impl<Bk: Backend> Batcher<MnistItem, MnistBatch<Bk>> for MnistBatcher<Bk> {
    fn batch(&self, items: Vec<MnistItem>) -> MnistBatch<Bk> {
        let b = items.len();
        let mut xs: Vec<f32> = Vec::with_capacity(b * 28 * 28);
        let mut ys: Vec<i64> = Vec::with_capacity(b);
        for it in items {
            xs.extend(it.image.iter().map(|&p| (p as f32) / 255.0));
            ys.push(it.label as i64);
        }
        let images = Tensor::<Bk, 2>::from_floats(xs, &self.device).reshape([b, 28 * 28]);
        let targets = Tensor::<Bk, 1, Int>::from_ints(ys, &self.device);
        MnistBatch { images, targets }
    }
}

// ------------------------------
// Train / Valid steps (docs style)
// ------------------------------
impl<Bk: AutodiffBackend> TrainStep<MnistBatch<Bk>, ClassificationOutput<Bk>> for ARNN<Bk> {
    fn step(&self, batch: MnistBatch<Bk>) -> TrainOutput<ClassificationOutput<Bk>> {
        let item = self.forward_classification(batch.images, batch.targets);
        // backward on the loss, return grads + item
        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl<Bk: Backend> ValidStep<MnistBatch<Bk>, ClassificationOutput<Bk>> for ARNN<Bk> {
    fn step(&self, batch: MnistBatch<Bk>) -> ClassificationOutput<Bk> {
        self.forward_classification(batch.images, batch.targets)
    }
}

// ------------------------------
// Main: datasets, learner, fit
// ------------------------------
fn main() {
    // Device / seed
    let device = NdArrayDevice::default();
    B::seed(42);

    // Data loaders
    let batch_size = 64;
    let train_loader = DataLoaderBuilder::new(MnistBatcher::<B>::new(device.clone()))
        .batch_size(batch_size)
        .shuffle(42)
        .num_workers(4)
        .build(MnistDataset::train());
    let valid_loader = DataLoaderBuilder::new(MnistBatcher::<B>::new(device.clone()))
        .batch_size(batch_size)
        .shuffle(42)
        .num_workers(4)
        .build(MnistDataset::test());

    // Model
    let cfg = ARNNConfig {
        state_size: 64,
        input_size: 28 * 28,
        cmp_size: 16,
        num_classes: 10,
        refine_steps: 6, // feel free to anneal 4→6→8
        alpha: 0.5,
        eps: 1e-8,
        class_weights: None, // or Some(vec![...]) if you want fixed weights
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
        .num_epochs(3)
        .summary()
        .build(
            model,
            burn::optim::AdamConfig::new().init(),
            1e-3, // learning rate
        );

    // Train → save
    let trained = learner.fit(train_loader, valid_loader);
    trained
        .save_file("artifacts/arnn", &CompactRecorder::new())
        .unwrap();
}
