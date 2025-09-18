use core::num;
use std::{
    f32::EPSILON,
    sync::Arc,
    thread::{JoinHandle, spawn},
};

use burn::{
    backend::ndarray::NdArrayDevice,
    nn::{LeakyRelu, LeakyReluConfig, Linear, LinearConfig},
    prelude::*,
    tensor::{self, linalg::l2_norm},
};

fn main() {
    type B = burn::backend::NdArray;

    let device = NdArrayDevice::default();
    let config = ARNNConfig {
        state_size: 32,
        input_size: 784,
        cmp_size: 16,
        num_classifications: 10,
    };

    let max_steps = 10000;

    let trials_per_thread = 10;
    let threads = 1;

    let mut handles: Vec<JoinHandle<Vec<f64>>> = vec![];
    let mut convergences = vec![];

    let dev_arc = Arc::new(device);

    for _ in 0..threads {
        let conf = config.clone();
        let dev = dev_arc.clone();
        let h = spawn(move || run_n::<B>(trials_per_thread, conf, max_steps, dev));
        handles.push(h);
    }

    for h in handles {
        let mut res = h.join().unwrap();
        convergences.append(&mut res);
    }

    println!(
        "\ntotal convergences: {}, probability of converging: {:.3}",
        convergences.len(),
        (convergences.len() as f64) / ((trials_per_thread * threads) as f64)
    );

    println!(
        "average steps to converge: {:.3}",
        convergences.iter().sum::<f64>() / (convergences.len() as f64)
    )
}

fn run_n<B: Backend>(
    n: usize,
    config: ARNNConfig,
    steps: usize,
    device: Arc<B::Device>,
) -> Vec<f64> {
    let mut convergences = vec![];

    for i in 0..n {
        let conv = run_trial::<B>(&config, steps, &device);

        match conv {
            Some(step) => {
                convergences.push(step as f64);
                println!("Trial {} converged after {} steps", i + 1, step);
            }
            None => {
                println!("Trial {} did not converge after {} steps", i + 1, steps);
            }
        }
    }

    convergences
}

fn run_trial<B: Backend>(config: &ARNNConfig, steps: usize, device: &B::Device) -> Option<usize> {
    let model: ARNN<B> = config.init(device);

    let test_in: Tensor<B, 1> = Tensor::random(
        [config.input_size],
        tensor::Distribution::Uniform(-1., 1.),
        device,
    );

    let mut state: Tensor<B, 1> = config.init_state(device);
    let mut state_prev = state.clone();

    for i in 0..steps {
        state = model.forward_step(test_in.clone(), state);
        // let classifications =
        //     tensor::activation::softmax(model.class_net.forward(state.clone()), 0);

        let diff_mag = l2_norm(state.clone() - state_prev.clone(), 0)
            .into_scalar()
            .elem::<f32>();
        state_prev = state.clone();

        //println!("{}: {:.3}", i, diff_mag.into_scalar().elem::<f32>());

        if !diff_mag.is_finite() {
            print!("NaN or INF -- ");
            return None;
        }

        if diff_mag.abs() <= EPSILON {
            return Some(i);
        }

        println!("{:.8}", diff_mag);
    }

    None
}

#[derive(Config)]
struct ARNNConfig {
    state_size: usize,
    input_size: usize,
    cmp_size: usize,
    num_classifications: usize,
}

#[derive(Module, Debug)]
struct ARNN<B: Backend> {
    k_net: Linear<B>,
    q_net: Linear<B>,
    v_net: Linear<B>,
    class_net: Linear<B>,
    act: LeakyRelu,
    state_size: usize,
    input_size: usize,
    cmp_size: usize,
    num_classifications: usize,
}

impl ARNNConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> ARNN<B> {
        ARNN {
            k_net: LinearConfig::new(self.state_size, self.input_size * self.cmp_size).init(device),
            q_net: LinearConfig::new(self.state_size, self.state_size * self.cmp_size).init(device),
            v_net: LinearConfig::new(self.state_size, self.state_size).init(device),
            class_net: LinearConfig::new(self.state_size, self.num_classifications).init(device),
            act: LeakyReluConfig::new().init(),
            state_size: self.state_size,
            input_size: self.input_size,
            cmp_size: self.cmp_size,
            num_classifications: self.num_classifications,
        }
    }

    fn init_state<B: Backend>(&self, device: &B::Device) -> Tensor<B, 1> {
        Tensor::random(
            [self.state_size],
            tensor::Distribution::Normal(-0.001, 0.001),
            device,
        )
    }
}

impl<B: Backend> ARNN<B> {
    pub fn forward(
        &self,
        init_state: Tensor<B, 1>,
        input: Tensor<B, 1>,
        steps: usize,
    ) -> Tensor<B, 1> {
        let mut state = init_state;

        for _ in 0..steps {
            state = self.forward_step(input.clone(), state);
        }

        let classifications = tensor::activation::softmax(self.class_net.forward(state), 0);
        classifications
    }

    pub fn forward_step(&self, input: Tensor<B, 1>, state: Tensor<B, 1>) -> Tensor<B, 1> {
        let query = self
            .act
            .forward(self.q_net.forward(state.clone()))
            .reshape([self.cmp_size, self.state_size]);
        let key = self
            .act
            .forward(self.k_net.forward(state.clone()))
            .reshape([self.cmp_size, self.input_size]);
        let value = self.act.forward(self.v_net.forward(state.clone()));

        let q_res = query.matmul(state.clone().unsqueeze_dim(1));
        let k_res = key.matmul(input.clone().unsqueeze_dim(1));

        let mag = l2_norm(q_res.clone(), 0)
            .squeeze(1)
            .mul(l2_norm(k_res.clone(), 0).squeeze(1));

        let ratio = q_res.clone().mul(k_res.clone()).sum().div(mag);

        let value = value.mul(ratio);

        state + value.reshape([self.state_size])
    }
}
