package cuhk.guitar

import android.content.Context
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.exp

data class ModelSpec(
    val name: String,
    val asset: String,
    val size: Int,
    val mean: FloatArray,
    val std: FloatArray,
    val inputScale: Float,
    val inputZeroPoint: Int,
    val outputScale: Float,
    val outputZeroPoint: Int,
    val labels: List<String>,
    val threshold: Float,
)

object Catalog {
    private val labels = listOf("Stratocaster", "Telecaster", "Les Paul", "SG", "Superstrat", "Offset")
    private val imagenetMean = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val imagenetStd = floatArrayOf(0.229f, 0.224f, 0.225f)

    val models = listOf(
        ModelSpec(
            name = "Base CNN",
            asset = "models/base_cnn.tflite",
            size = 128,
            mean = floatArrayOf(0.5f, 0.5f, 0.5f),
            std = floatArrayOf(0.5f, 0.5f, 0.5f),
            inputScale = 0.0078431377f,
            inputZeroPoint = -1,
            outputScale = 0.0723968f,
            outputZeroPoint = 24,
            labels = labels,
            threshold = 0.9f,
        ),
        ModelSpec(
            name = "MobileNetV3-Small",
            asset = "models/mobilenet_v3_small.tflite",
            size = 224,
            mean = imagenetMean,
            std = imagenetStd,
            inputScale = 0.018658448f,
            inputZeroPoint = -14,
            outputScale = 0.12158285f,
            outputZeroPoint = -10,
            labels = labels,
            threshold = 0.9f,
        ),
        ModelSpec(
            name = "ResNet-18",
            asset = "models/resnet18.tflite",
            size = 224,
            mean = imagenetMean,
            std = imagenetStd,
            inputScale = 0.018658448f,
            inputZeroPoint = -14,
            outputScale = 0.13670297f,
            outputZeroPoint = -23,
            labels = labels,
            threshold = 0.9f,
        ),
        ModelSpec(
            name = "VGG-16",
            asset = "models/vgg16.tflite",
            size = 224,
            mean = imagenetMean,
            std = imagenetStd,
            inputScale = 0.018658448f,
            inputZeroPoint = -14,
            outputScale = 0.70613533f,
            outputZeroPoint = 38,
            labels = labels,
            threshold = 0.9f,
        ),
    )

    const val DEFAULT = 2
}

class Classifier(
    val spec: ModelSpec,
    private val interpreter: Interpreter,
    val delegate: String,
) {
    private val input = ByteBuffer.allocateDirect(spec.size * spec.size * 3).order(ByteOrder.nativeOrder())
    private val output = ByteBuffer.allocateDirect(6).order(ByteOrder.nativeOrder())

    fun run(bytes: ByteArray): Result {
        input.clear()
        input.put(bytes)
        input.rewind()
        output.clear()
        interpreter.run(input, output)
        output.rewind()
        val logits = FloatArray(6)
        for (index in logits.indices) {
            val quantized = output.get().toInt()
            logits[index] = (quantized - spec.outputZeroPoint) * spec.outputScale
        }
        val probabilities = softmax(logits)
        val best = probabilities.indices.maxBy { probabilities[it] }
        val shown = if (probabilities[best] >= spec.threshold) spec.labels[best] else "Unknown"
        return Result(shown, probabilities[best], spec.labels[best])
    }

    fun close() {
        interpreter.close()
    }

    data class Result(val shown: String, val probability: Float, val bestLabel: String)

    companion object {
        fun open(context: Context, spec: ModelSpec): Classifier {
            val model = loadModel(context, spec)
            val nnapi = try {
                NnApiDelegate()
            } catch (error: Throwable) {
                Log.w(TAG, "NNAPI unavailable", error)
                null
            }
            if (nnapi != null) {
                try {
                    val options = Interpreter.Options().setNumThreads(4).addDelegate(nnapi)
                    val interpreter = Interpreter(model, options)
                    try {
                        probe(interpreter, spec)
                    } catch (error: Throwable) {
                        interpreter.close()
                        throw error
                    }
                    Log.i(TAG, "delegate nnapi")
                    return Classifier(spec, interpreter, "nnapi")
                } catch (error: Throwable) {
                    Log.w(TAG, "NNAPI probe failed", error)
                    nnapi.close()
                }
            }
            val interpreter = Interpreter(model, Interpreter.Options().setNumThreads(4))
            try {
                probe(interpreter, spec)
            } catch (error: Throwable) {
                interpreter.close()
                throw error
            }
            Log.i(TAG, "delegate cpu")
            return Classifier(spec, interpreter, "cpu")
        }

        private fun probe(interpreter: Interpreter, spec: ModelSpec) {
            val input = ByteBuffer.allocateDirect(spec.size * spec.size * 3).order(ByteOrder.nativeOrder())
            val output = ByteBuffer.allocateDirect(6).order(ByteOrder.nativeOrder())
            interpreter.run(input, output)
        }

        private fun loadModel(context: Context, spec: ModelSpec): ByteBuffer {
            val descriptor = context.assets.openFd(spec.asset)
            FileInputStream(descriptor.fileDescriptor).channel.use { channel ->
                return channel.map(FileChannel.MapMode.READ_ONLY, descriptor.startOffset, descriptor.declaredLength)
            }
        }

        private const val TAG = "Guitar"
    }
}

private fun softmax(logits: FloatArray): FloatArray {
    val peak = logits.max()
    var sum = 0.0
    val exponents = DoubleArray(logits.size)
    for (index in logits.indices) {
        exponents[index] = exp((logits[index] - peak).toDouble())
        sum += exponents[index]
    }
    return FloatArray(logits.size) { (exponents[it] / sum).toFloat() }
}
