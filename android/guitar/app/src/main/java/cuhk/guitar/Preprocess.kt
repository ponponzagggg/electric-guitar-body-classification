package cuhk.guitar

import androidx.camera.core.ImageProxy
import java.nio.ByteBuffer
import kotlin.math.floor
import kotlin.math.roundToInt

class Frame(
    val width: Int,
    val height: Int,
    val rotation: Int,
    val y: ByteArray,
    val u: ByteArray,
    val v: ByteArray,
    val yRow: Int,
    val yPixel: Int,
    val uRow: Int,
    val uPixel: Int,
    val vRow: Int,
    val vPixel: Int,
)

class Preprocessor(private val spec: ModelSpec) {
    fun encode(frame: Frame): ByteArray {
        val swapped = frame.rotation == 90 || frame.rotation == 270
        val uprightW = if (swapped) frame.height else frame.width
        val uprightH = if (swapped) frame.width else frame.height
        val size = spec.size
        val bytes = ByteArray(size * size * 3)
        var offset = 0
        for (oy in 0 until size) {
            val fy = (oy + 0.5f) * uprightH / size - 0.5f
            val y0 = floor(fy.toDouble()).toInt()
            val wy = fy - y0
            for (ox in 0 until size) {
                val fx = (ox + 0.5f) * uprightW / size - 0.5f
                val x0 = floor(fx.toDouble()).toInt()
                val wx = fx - x0
                val p00 = uprightRgb(frame, uprightW, uprightH, x0, y0)
                val p10 = uprightRgb(frame, uprightW, uprightH, x0 + 1, y0)
                val p01 = uprightRgb(frame, uprightW, uprightH, x0, y0 + 1)
                val p11 = uprightRgb(frame, uprightW, uprightH, x0 + 1, y0 + 1)
                bytes[offset++] = quantize(mix(p00, p10, p01, p11, wx, wy, 16), 0)
                bytes[offset++] = quantize(mix(p00, p10, p01, p11, wx, wy, 8), 1)
                bytes[offset++] = quantize(mix(p00, p10, p01, p11, wx, wy, 0), 2)
            }
        }
        return bytes
    }

    private fun quantize(sample: Float, channel: Int): Byte {
        val normalized = (sample / 255f - spec.mean[channel]) / spec.std[channel]
        return (normalized / spec.inputScale + spec.inputZeroPoint).roundToInt().coerceIn(-128, 127).toByte()
    }

    private fun mix(p00: Int, p10: Int, p01: Int, p11: Int, wx: Float, wy: Float, shift: Int): Float {
        val top = ((p00 shr shift) and 0xff) * (1f - wx) + ((p10 shr shift) and 0xff) * wx
        val bottom = ((p01 shr shift) and 0xff) * (1f - wx) + ((p11 shr shift) and 0xff) * wx
        return top * (1f - wy) + bottom * wy
    }

    private fun uprightRgb(frame: Frame, width: Int, height: Int, x: Int, y: Int): Int {
        if (x !in 0 until width || y !in 0 until height) return 0
        val (sx, sy) = sensor(x, y, frame.width, frame.height, frame.rotation)
        return rgbAt(frame, sx, sy)
    }

    companion object {
        fun frameOf(image: ImageProxy): Frame {
            val y = image.planes[0]
            val u = image.planes[1]
            val v = image.planes[2]
            return Frame(
                width = image.width,
                height = image.height,
                rotation = image.imageInfo.rotationDegrees,
                y = bytes(y.buffer),
                u = bytes(u.buffer),
                v = bytes(v.buffer),
                yRow = y.rowStride,
                yPixel = y.pixelStride,
                uRow = u.rowStride,
                uPixel = u.pixelStride,
                vRow = v.rowStride,
                vPixel = v.pixelStride,
            )
        }

        fun benchmark(): String {
            val frame = synthetic(1280, 720, 90)
            val specs = listOf(baseSpec(), convnextSpec())
            val lines = mutableListOf("source 1280x720 NV21, rotation 90, 5 warmup, 20 timed")
            for (spec in specs) {
                val preprocessor = Preprocessor(spec)
                repeat(5) { preprocessor.encode(frame) }
                val samples = DoubleArray(20)
                var checksum = 0
                for (index in samples.indices) {
                    val started = System.nanoTime()
                    val encoded = preprocessor.encode(frame)
                    samples[index] = (System.nanoTime() - started) / 1_000_000.0
                    checksum += encoded[encoded.size / 2].toInt()
                }
                samples.sort()
                val mean = samples.average()
                val median = (samples[9] + samples[10]) / 2.0
                lines += String.format(
                    "%s size=%d mean=%.2f median=%.2f min=%.2f max=%.2f checksum=%d",
                    spec.name,
                    spec.size,
                    mean,
                    median,
                    samples.first(),
                    samples.last(),
                    checksum,
                )
            }
            return lines.joinToString("\n")
        }

        private fun synthetic(width: Int, height: Int, rotation: Int): Frame {
            val y = ByteArray(width * height)
            val chromaW = width / 2
            val chromaH = height / 2
            val u = ByteArray(chromaW * chromaH)
            val v = ByteArray(chromaW * chromaH)
            for (index in y.indices) y[index] = ((index * 17) and 0xff).toByte()
            for (index in u.indices) {
                u[index] = 128.toByte()
                v[index] = ((90 + index) and 0xff).toByte()
            }
            return Frame(width, height, rotation, y, u, v, width, 1, chromaW, 1, chromaW, 1)
        }

        private fun baseSpec(): ModelSpec {
            return ModelSpec(
                name = "Base CNN",
                asset = "",
                size = 128,
                mean = floatArrayOf(0.5f, 0.5f, 0.5f),
                std = floatArrayOf(0.5f, 0.5f, 0.5f),
                inputScale = 0.0078431377f,
                inputZeroPoint = -1,
                outputScale = 1f,
                outputZeroPoint = 0,
                labels = emptyList(),
                threshold = 0.8f,
            )
        }

        private fun convnextSpec(): ModelSpec {
            return ModelSpec(
                name = "ConvNeXt-Tiny",
                asset = "",
                size = 224,
                mean = floatArrayOf(0.485f, 0.456f, 0.406f),
                std = floatArrayOf(0.229f, 0.224f, 0.225f),
                inputScale = 0.018658448f,
                inputZeroPoint = -14,
                outputScale = 1f,
                outputZeroPoint = 0,
                labels = emptyList(),
                threshold = 0.8f,
            )
        }

        private fun bytes(buffer: ByteBuffer): ByteArray {
            val copy = buffer.duplicate()
            copy.rewind()
            val out = ByteArray(copy.remaining())
            copy.get(out)
            return out
        }
    }
}

private fun sensor(ux: Int, uy: Int, width: Int, height: Int, rotation: Int): Pair<Int, Int> {
    return when (rotation) {
        90 -> uy to height - 1 - ux
        270 -> width - 1 - uy to ux
        180 -> width - 1 - ux to height - 1 - uy
        else -> ux to uy
    }
}

private fun rgbAt(frame: Frame, x: Int, y: Int): Int {
    if (x !in 0 until frame.width || y !in 0 until frame.height) return 0
    val luma = plane(frame.y, frame.yRow, frame.yPixel, x, y)
    val du = plane(frame.u, frame.uRow, frame.uPixel, x / 2, y / 2) - 128
    val dv = plane(frame.v, frame.vRow, frame.vPixel, x / 2, y / 2) - 128
    val red = (luma + 1.402f * dv).roundToInt().coerceIn(0, 255)
    val green = (luma - 0.344136f * du - 0.714136f * dv).roundToInt().coerceIn(0, 255)
    val blue = (luma + 1.772f * du).roundToInt().coerceIn(0, 255)
    return (red shl 16) or (green shl 8) or blue
}

private fun plane(data: ByteArray, rowStride: Int, pixelStride: Int, x: Int, y: Int): Int {
    val index = y * rowStride + x * pixelStride
    if (index !in data.indices) return 0
    return data[index].toInt() and 0xff
}
