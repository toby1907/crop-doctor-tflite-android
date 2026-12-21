package com.toby1907.cropdoctor.ml

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

data class InferenceResult(
    val topClassIndex: Int,
    val topClassName: String,
    val confidence: Float,
    val probabilities: FloatArray,
    val latencyMs: Double
)

/**
 * Zero-dependency core TensorFlow Lite classifier using native MappedByteBuffer loading
 * and raw [0, 255] RGB float32 ByteBuffer inputs (compatible with AGP 8+ without
 * tensorflow-lite-support namespace collisions).
 */
class DiseaseClassifier(
    context: Context,
    val modelFileName: String,
    numThreads: Int = 4
) : Closeable {

    val labels: List<String> = context.assets
        .open("labels.txt")
        .bufferedReader()
        .useLines { lines -> lines.map { it.trim() }.filter { it.isNotEmpty() }.toList() }

    val modelSizeBytes: Long
    val modelSizeMb: Double

    private val interpreter: Interpreter
    private val pixelBuffer = IntArray(PixelBufferUtils.INPUT_WIDTH * PixelBufferUtils.INPUT_HEIGHT)
    private val inputBuffer: ByteBuffer = ByteBuffer
        .allocateDirect(PixelBufferUtils.INPUT_BYTE_SIZE)
        .order(ByteOrder.nativeOrder())
    private val outputBuffer: Array<FloatArray>

    init {
        val assetPath = "models/$modelFileName"
        val (mappedModel, sizeBytes) = loadMappedModelFile(context, assetPath)
        modelSizeBytes = sizeBytes
        modelSizeMb = sizeBytes.toDouble() / (1024.0 * 1024.0)

        val options = Interpreter.Options().apply {
            setNumThreads(numThreads)
        }
        interpreter = Interpreter(mappedModel, options)
        interpreter.allocateTensors()

        val outputShape = interpreter.getOutputTensor(0).shape()
        val numClasses = outputShape.last()
        require(numClasses == labels.size) {
            "Model outputs $numClasses classes, but labels.txt has ${labels.size} entries"
        }
        outputBuffer = Array(1) { FloatArray(numClasses) }
    }

    fun classify(bitmap: Bitmap): InferenceResult {
        val rgbBitmap = ensureArgb224(bitmap)
        rgbBitmap.getPixels(
            pixelBuffer,
            0,
            PixelBufferUtils.INPUT_WIDTH,
            0,
            0,
            PixelBufferUtils.INPUT_WIDTH,
            PixelBufferUtils.INPUT_HEIGHT
        )
        if (rgbBitmap !== bitmap) {
            rgbBitmap.recycle()
        }

        PixelBufferUtils.packArgbPixelsToRawRgbFloatBuffer(pixelBuffer, inputBuffer)

        // Isolate pure TFLite interpreter inference latency using monotonic nanosecond clock
        val startNanos = SystemClock.elapsedRealtimeNanos()
        interpreter.run(inputBuffer, outputBuffer)
        val endNanos = SystemClock.elapsedRealtimeNanos()
        val latencyMs = (endNanos - startNanos) / 1_000_000.0

        val probs = outputBuffer[0].copyOf()
        var bestIdx = 0
        var bestProb = probs[0]
        for (i in 1 until probs.size) {
            if (probs[i] > bestProb) {
                bestProb = probs[i]
                bestIdx = i
            }
        }

        return InferenceResult(
            topClassIndex = bestIdx,
            topClassName = labels[bestIdx],
            confidence = bestProb,
            probabilities = probs,
            latencyMs = latencyMs
        )
    }

    private fun ensureArgb224(source: Bitmap): Bitmap {
        val scaled = if (
            source.width == PixelBufferUtils.INPUT_WIDTH &&
            source.height == PixelBufferUtils.INPUT_HEIGHT
        ) {
            source
        } else {
            Bitmap.createScaledBitmap(
                source,
                PixelBufferUtils.INPUT_WIDTH,
                PixelBufferUtils.INPUT_HEIGHT,
                true
            )
        }
        return if (scaled.config == Bitmap.Config.ARGB_8888) {
            scaled
        } else {
            val converted = scaled.copy(Bitmap.Config.ARGB_8888, false)
            if (scaled !== source) scaled.recycle()
            converted
        }
    }

    private fun loadMappedModelFile(context: Context, assetPath: String): Pair<MappedByteBuffer, Long> {
        context.assets.openFd(assetPath).use { afd ->
            FileInputStream(afd.fileDescriptor).use { inputStream ->
                val channel = inputStream.channel
                val mapped = channel.map(
                    FileChannel.MapMode.READ_ONLY,
                    afd.startOffset,
                    afd.declaredLength
                )
                return mapped to afd.declaredLength
            }
        }
    }

    override fun close() {
        interpreter.close()
    }

    companion object {
        fun listAvailableModels(context: Context): List<String> {
            return (context.assets.list("models") ?: emptyArray())
                .filter { it.endsWith(".tflite", ignoreCase = true) }
                .sorted()
        }
    }
}
