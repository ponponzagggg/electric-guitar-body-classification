param(
    [string]$Serial = "",
    [string]$Benchmark = "/data/local/tmp/benchmark_litert_model",
    [string]$Plugins = "/data/local/tmp/litert_plugins",
    [string]$Log = "results/device_bench/bench_mean.txt",
    [int]$Runs = 5,
    [int]$Warmup = 5
)

$adb = if ($Serial) { @("-s", $Serial) } else { @() }
$models = [ordered]@{
    "base_cnn"           = "results/device_bench/base_cnn_tf/base_cnn_full_integer_quant.tflite"
    "mobilenet_v3_small" = "results/device_bench/mobilenet_v3_small_tf/mobilenet_v3_small_full_integer_quant.tflite"
    "resnet18"           = "results/device_bench/resnet18_tf/resnet18_full_integer_quant.tflite"
    "vgg16"              = "results/device_bench/vgg16_tf/vgg16_full_integer_quant.tflite"
    "convnext_tiny"      = "results/device_bench/convnext_tiny_tf/convnext_tiny_nchw_full_integer_quant.tflite"
}

& adb @adb push results/device_bench/litert_plugins $Plugins | Out-Null
Set-Content -Path $Log -Value "" -Encoding utf8

foreach ($name in $models.Keys) {
    $remote = "/data/local/tmp/$name.tflite"
    & adb @adb push $models[$name] $remote | Out-Null
    $common = "--graph=$remote --num_runs=$Runs --min_secs=0 --warmup_runs=$Warmup --warmup_min_secs=0 --num_threads=4"
    $targets = [ordered]@{
        "cpu" = "$Benchmark $common --use_cpu=true"
        "npu" = "$Benchmark $common --use_npu=true --require_full_delegation=true --dispatch_library_path=$Plugins --compiler_plugin_library_path=$Plugins"
    }
    foreach ($target in $targets.Keys) {
        Add-Content -Path $Log -Value "===== $name $target =====" -Encoding utf8
        $output = & adb @adb shell $targets[$target] 2>&1 | Out-String
        Add-Content -Path $Log -Value $output -Encoding utf8
        $mean = [regex]::Match($output, "Inference \(avg\):\s+([0-9.]+) ms")
        $value = if ($mean.Success) { "$($mean.Groups[1].Value) ms" } else { "failed" }
        Write-Host ("{0,-20} {1,-4} {2}" -f $name, $target, $value)
    }
}
