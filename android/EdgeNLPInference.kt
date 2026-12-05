package ai.edgenlp.mobile

import android.content.Context
import ai.onnxruntime.*
import java.io.File
import java.io.FileOutputStream
import java.nio.LongBuffer
import kotlin.system.measureNanoTime

/**
 * EdgeNLP Mobile Inference Runner
 *
 * Runs local on-device sentiment inference using ONNX Runtime Mobile
 * for the ultra-compact BERT-Tiny student model (4.38M parameters, ~4.3 MB INT8).
 *
 * Requirements in build.gradle.kts:
 *   implementation("com.microsoft.onnxruntime:onnxruntime-android:1.17.0")
 */
class EdgeNLPInference private constructor(
    private val ortEnv: OrtEnvironment,
    private val ortSession: OrtSession
) {

    data class PredictionResult(
        val sentiment: String,
        val positiveProbability: Float,
        val negativeProbability: Float,
        val inferenceLatencyMs: Double
    )

    data class BenchmarkSummary(
        val sampleCount: Int,
        val medianLatencyMs: Double,
        val p95LatencyMs: Double,
        val minLatencyMs: Double,
        val maxLatencyMs: Double
    )

    companion object {
        private const val MODEL_ASSET_NAME = "edgenlp_sentiment_mobile_int8.onnx"
        private const val MAX_SEQ_LENGTH = 64

        /**
         * Initializes the ONNX Runtime session from Android assets.
         */
        fun create(context: Context): EdgeNLPInference {
            val env = OrtEnvironment.getEnvironment()
            val modelFile = copyAssetToFile(context, MODEL_ASSET_NAME)

            val sessionOptions = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2) // Optimal for mobile efficiency cores
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }

            val session = env.createSession(modelFile.absolutePath, sessionOptions)
            return EdgeNLPInference(env, session)
        }

        private fun copyAssetToFile(context: Context, assetName: String): File {
            val targetFile = File(context.filesDir, assetName)
            if (!targetFile.exists()) {
                context.assets.open(assetName).use { inputStream ->
                    FileOutputStream(targetFile).use { outputStream ->
                        inputStream.copyTo(outputStream)
                    }
                }
            }
            return targetFile
        }
    }

    /**
     * Executes single-sentence sentiment inference.
     *
     * @param inputIds Token IDs array of length [MAX_SEQ_LENGTH]
     * @param attentionMask Attention mask array of length [MAX_SEQ_LENGTH]
     */
    fun predict(inputIds: LongArray, attentionMask: LongArray): PredictionResult {
        val shape = longArrayOf(1, MAX_SEQ_LENGTH.toLong())

        val inputIdsBuffer = LongBuffer.wrap(inputIds)
        val attentionMaskBuffer = LongBuffer.wrap(attentionMask)

        val inputIdsTensor = OnnxTensor.createTensor(ortEnv, inputIdsBuffer, shape)
        val attentionMaskTensor = OnnxTensor.createTensor(ortEnv, attentionMaskBuffer, shape)

        val inputs = mapOf(
            "input_ids" to inputIdsTensor,
            "attention_mask" to attentionMaskTensor
        )

        var logits: Array<FloatArray>? = null
        val elapsedNano = measureNanoTime {
            ortSession.run(inputs).use { results ->
                @Suppress("UNCHECKED_CAST")
                logits = results[0].value as Array<FloatArray>
            }
        }

        inputIdsTensor.close()
        attentionMaskTensor.close()

        val rawLogits = logits?.get(0) ?: floatArrayOf(0f, 0f)
        val exp0 = Math.exp(rawLogits[0].toDouble()).toFloat()
        val exp1 = Math.exp(rawLogits[1].toDouble()).toFloat()
        val sum = exp0 + exp1
        val probNeg = exp0 / sum
        val probPos = exp1 / sum

        val sentiment = if (probPos >= probNeg) "POSITIVE" else "NEGATIVE"
        val latencyMs = elapsedNano / 1_000_000.0

        return PredictionResult(
            sentiment = sentiment,
            positiveProbability = probPos,
            negativeProbability = probNeg,
            inferenceLatencyMs = latencyMs
        )
    }

    /**
     * Benchmarks steady-state inference on mobile device.
     */
    fun runBenchmark(warmupRuns: Int = 5, testRuns: Int = 30): BenchmarkSummary {
        val dummyIds = LongArray(MAX_SEQ_LENGTH) { 101L } // CLS token repeated
        val dummyMask = LongArray(MAX_SEQ_LENGTH) { 1L }

        // Warm-up runs
        repeat(warmupRuns) {
            predict(dummyIds, dummyMask)
        }

        // Timed measurement runs
        val latencies = mutableListOf<Double>()
        repeat(testRuns) {
            val res = predict(dummyIds, dummyMask)
            latencies.add(res.inferenceLatencyMs)
        }

        latencies.sort()
        val median = latencies[latencies.size / 2]
        val p95 = latencies[(latencies.size * 0.95).toInt()]
        val min = latencies.first()
        val max = latencies.last()

        return BenchmarkSummary(
            sampleCount = testRuns,
            medianLatencyMs = median,
            p95LatencyMs = p95,
            minLatencyMs = min,
            maxLatencyMs = max
        )
    }

    fun close() {
        ortSession.close()
        ortEnv.close()
    }
}
