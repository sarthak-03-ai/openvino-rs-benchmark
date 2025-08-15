use openvino::{Core, ElementType, Shape, Tensor};
use rand::distr::{Distribution, Uniform};
use rand::thread_rng;
use std::time::Instant;
use clap::{Arg, Command};
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Enable debug logging
    // std::env::set_var("RUST_LOG", "debug");

    // Define CLI arguments
    let matches = Command::new("OpenVINO Inference CLI")
        .version("1.0")
        .about("Runs inference on an ONNX model with specified iterations")
        .arg(
            Arg::new("model_path")
                .long("model")
                .value_name("PATH")
                .help("Path to the ONNX model file")
                .required(true),
        )
        .arg(
            Arg::new("iterations")
                .long("iterations")
                .value_name("NUM")
                .help("Number of inference iterations")
                .default_value("10")
                .value_parser(clap::value_parser!(usize)),
        )
        .get_matches();

    let model_path = matches.get_one::<String>("model_path").unwrap();
    let iterations: usize = *matches.get_one::<usize>("iterations").unwrap();

    // Initialize OpenVINO
    let mut core = Core::new().map_err(|e| format!("Failed to initialize Core: {}", e))?;

    // Read model file into a buffer
    let model_buffer = fs::read(model_path).map_err(|e| {
        format!("Failed to read model file from {}: {}", model_path, e)
    })?;

    // Load model from buffer
    let model = core.read_model_from_buffer(&model_buffer, None).map_err(|e| {
        format!("Failed to read model from buffer: {}", e)
    })?;
    // Compile model for CPU to match OpenVinoDelegate default
    let mut compiled_model = core.compile_model(&model, "GPU".into()).map_err(|e| {
        format!("Failed to compile model: {}", e)
    })?;
    // Get the first input's name and shape
    let input = compiled_model.get_input_by_index(0).map_err(|e| {
        format!("Failed to get input at index 0: {}", e)
    })?;
    let input_name = input.get_name().map_err(|e| {
        format!("Failed to get input name: {}", e)
    })?;
    let input_shape = input.get_shape().map_err(|e| {
        format!("Failed to get input shape: {}", e)
    })?;

    // Get dimensions
    let dims = input_shape.get_dimensions();
    let size = dims.iter().product::<i64>();
    println!("Input: Name = {}, Shape = {:?}", input_name, dims);

    // Get all output names for consistency with OpenVinoDelegate
    let output_count = model.get_outputs_len().map_err(|e| {
        format!("Failed to get output count: {}", e)
    })?;
    if output_count == 0 {
        return Err("Model has no outputs".into());
    }
    let mut output_names = Vec::new();
    for i in 0..output_count {
        let output = compiled_model.get_output_by_index(i).map_err(|e| {
            format!("Failed to get output at index {}: {}", i, e)
        })?;
        let output_name = output.get_name().map_err(|e| {
            format!("Failed to get output name at index {}: {}", i, e)
        })?;
        println!("Output {}: Name = {}", i, output_name);
        output_names.push(output_name);
    }

    
    let mut infer_request = compiled_model.create_infer_request().map_err(|e| {
        format!("Failed to create infer request: {}", e)
    })?;

    // Create tensor with the input shape
    let mut tensor = Tensor::new(ElementType::F32, &input_shape).map_err(|e| {
        format!("Failed to create tensor with shape {:?}", dims)
    })?;
    let uniform = Uniform::new(0.0, 1.0)?;
    let mut rng = thread_rng();
    let data: Vec<f32> = (0..size as usize)
        .map(|_| uniform.sample(&mut rng))
        .collect();
    tensor.get_data_mut::<f32>().map_err(|e| {
        format!("Failed to get tensor data: {}", e)
    })?.copy_from_slice(&data);

    // Run inference loop and collect outputs
    let mut output_avgs = Vec::new();
    let start = Instant::now();
    for i in 0..iterations {
        infer_request.set_tensor(&input_name, &tensor).map_err(|e| {
            format!("Failed to set tensor for input {}: {}", input_name, e)
        })?;
        infer_request.infer().map_err(|e| {
            format!("Inference failed at iteration {}: {}", i, e)
        })?;
        for (j, output_name) in output_names.iter().enumerate() {
            let output_tensor = infer_request.get_tensor(output_name).map_err(|e| {
                format!("Failed to get output tensor {}: {}", output_name, e)
            })?;
            let output_data = output_tensor.get_data::<f32>().map_err(|e| {
                format!("Failed to get output data as f32: {}", e)
            })?;
            let avg = output_data.iter().sum::<f32>() / output_data.len() as f32;
            output_avgs.push(avg);
        }
    }
    let duration = start.elapsed();

    // Print results
    println!(
        "Inference time for {} iterations: {:.2} ms (average: {:.2} ms per iteration)",
        iterations,
        duration.as_secs_f64() * 1000.0,
        duration.as_secs_f64() * 1000.0 / iterations as f64
    );

    Ok(())
}