package com.eqtl.vision.inference

import android.content.Context
import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.Log
import com.eqtl.vision.model.DeviceConfig
import com.eqtl.vision.model.Detection
import com.eqtl.vision.model.InferenceResult
import com.eqtl.vision.model.InferenceState
import com.eqtl.vision.model.ReadingGrade
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * EQTL Vision - Serviço de Inferência TFLite
 * Com separação de dígitos do canal e principais
 */
class TFLiteInferenceService(private val context: Context) {
    
    companion object {
        private const val TAG = "TFLiteInference"
        
        private const val MODEL_1_FILENAME = "model1.tflite"
        private const val MODEL_2_FILENAME = "model2.tflite"
        private const val MODEL_3_FILENAME = "model3.tflite"
        
        private const val INPUT_SIZE = 640
        private const val NUM_DETECTIONS = 8400
        private const val MODEL_1_FEATURES = 14
        private const val MODEL_2_3_FEATURES = 17
        
        // Thresholds
        private const val CONFIDENCE_THRESHOLD = 0.25f
        private const val IOU_THRESHOLD = 0.45f
        
        // Separação Canal/Principais (do Python)
        private const val HEIGHT_RATIO_THRESHOLD = 0.75f
        private const val SPACING_MULTIPLIER = 1.4f
        private const val MAX_CHANNEL_DIGITS = 3
    }
    
    private var interpreter1: Interpreter? = null
    private var interpreter2: Interpreter? = null
    private var interpreter3: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null
    
    private lateinit var deviceConfig: DeviceConfig
    private val deviceOptimizer = DeviceOptimizer(context)
    
    private var isInitialized = false
    private var _state: InferenceState = InferenceState.Uninitialized
    val state: InferenceState get() = _state
    
    private lateinit var inputBuffer: ByteBuffer
    private lateinit var outputBuffer1: Array<Array<FloatArray>>
    private lateinit var outputBuffer2: Array<Array<FloatArray>>
    private lateinit var outputBuffer3: Array<Array<FloatArray>>
    
    private var lastInferenceTimeMs: Long = 0
    
    var lastDebugBitmap: Bitmap? = null
        private set
    
    // ================================================================
    // INICIALIZAÇÃO
    // ================================================================
    
    suspend fun initializeModels(
        onProgress: (String, Float) -> Unit
    ): Boolean = withContext(Dispatchers.IO) {
        try {
            _state = InferenceState.Loading(0f, "Detectando dispositivo...")
            deviceConfig = deviceOptimizer.detectDeviceConfig()
            Log.i(TAG, "Device: ${deviceConfig.tier}, GPU: ${deviceConfig.useGPU}")
            
            onProgress("Configurando...", 0.1f)
            
            if (deviceConfig.useGPU && isGpuDelegateSupported()) {
                try {
                    gpuDelegate = GpuDelegate()
                    Log.i(TAG, "GPU Delegate OK")
                } catch (e: Exception) {
                    Log.w(TAG, "GPU failed: ${e.message}")
                }
            }
            
            _state = InferenceState.Loading(0.2f, "Carregando modelo 1/3...")
            onProgress("Carregando modelo 1/3...", 0.2f)
            interpreter1 = loadModel(MODEL_1_FILENAME)
            logModelInfo(interpreter1!!, "Model1")
            
            _state = InferenceState.Loading(0.5f, "Carregando modelo 2/3...")
            onProgress("Carregando modelo 2/3...", 0.5f)
            interpreter2 = loadModel(MODEL_2_FILENAME)
            logModelInfo(interpreter2!!, "Model2")
            
            _state = InferenceState.Loading(0.8f, "Carregando modelo 3/3...")
            onProgress("Carregando modelo 3/3...", 0.8f)
            interpreter3 = loadModel(MODEL_3_FILENAME)
            logModelInfo(interpreter3!!, "Model3")
            
            _state = InferenceState.Loading(0.9f, "Inicializando...")
            onProgress("Inicializando...", 0.9f)
            initializeBuffers()
            warmupModels()
            
            isInitialized = true
            _state = InferenceState.Ready
            onProgress("Pronto!", 1.0f)
            
            Log.i(TAG, "=== MODELOS CARREGADOS ===")
            true
        } catch (e: Exception) {
            Log.e(TAG, "Falha", e)
            _state = InferenceState.Error(e.message ?: "Erro")
            false
        }
    }
    
    private fun logModelInfo(interpreter: Interpreter, name: String) {
        val input = interpreter.getInputTensor(0)
        val output = interpreter.getOutputTensor(0)
        Log.i(TAG, "$name - In:${input.shape().contentToString()} Out:${output.shape().contentToString()}")
    }
    
    private fun loadModel(filename: String): Interpreter {
        val buffer = loadModelFile(context.assets, filename)
        val options = Interpreter.Options().apply {
            setNumThreads(deviceConfig.numThreads)
            gpuDelegate?.let { addDelegate(it) }
            setUseXNNPACK(true)
        }
        return Interpreter(buffer, options)
    }
    
    private fun loadModelFile(assets: AssetManager, filename: String): MappedByteBuffer {
        val fd = assets.openFd(filename)
        val input = FileInputStream(fd.fileDescriptor)
        return input.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
    }
    
    private fun isGpuDelegateSupported() = CompatibilityList().isDelegateSupportedOnThisDevice
    
    private fun initializeBuffers() {
        inputBuffer = ByteBuffer.allocateDirect(4 * INPUT_SIZE * INPUT_SIZE * 3)
        inputBuffer.order(ByteOrder.nativeOrder())
        outputBuffer1 = Array(1) { Array(MODEL_1_FEATURES) { FloatArray(NUM_DETECTIONS) } }
        outputBuffer2 = Array(1) { Array(MODEL_2_3_FEATURES) { FloatArray(NUM_DETECTIONS) } }
        outputBuffer3 = Array(1) { Array(MODEL_2_3_FEATURES) { FloatArray(NUM_DETECTIONS) } }
    }
    
    private fun warmupModels() {
        val dummy = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
        try {
            prepareInputBuffer(dummy)
            interpreter1?.run(inputBuffer, outputBuffer1)
            inputBuffer.rewind()
            interpreter2?.run(inputBuffer, outputBuffer2)
            inputBuffer.rewind()
            interpreter3?.run(inputBuffer, outputBuffer3)
        } catch (e: Exception) { }
        dummy.recycle()
    }
    
    private fun prepareInputBuffer(bitmap: Bitmap) {
        inputBuffer.rewind()
        val resized = if (bitmap.width != INPUT_SIZE || bitmap.height != INPUT_SIZE) {
            Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true)
        } else bitmap
        
        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        resized.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        
        for (pixel in pixels) {
            inputBuffer.putFloat(((pixel shr 16) and 0xFF) / 255f)
            inputBuffer.putFloat(((pixel shr 8) and 0xFF) / 255f)
            inputBuffer.putFloat((pixel and 0xFF) / 255f)
        }
        inputBuffer.rewind()
        if (resized != bitmap) resized.recycle()
    }
    
    // ================================================================
    // INFERÊNCIA PRINCIPAL
    // ================================================================
    
    fun runInference(bitmap: Bitmap): InferenceResult {
        if (!isInitialized) {
            Log.e(TAG, "Não inicializado!")
            return InferenceResult.empty()
        }
        
        val startTime = System.currentTimeMillis()
        
        try {
            Log.d(TAG, "=== INICIANDO INFERÊNCIA ===")
            Log.d(TAG, "Bitmap: ${bitmap.width}x${bitmap.height}")
            
            // Preparar entrada
            prepareInputBuffer(bitmap)
            
            // Executar os 3 modelos
            interpreter1?.run(inputBuffer, outputBuffer1)
            inputBuffer.rewind()
            interpreter2?.run(inputBuffer, outputBuffer2)
            inputBuffer.rewind()
            interpreter3?.run(inputBuffer, outputBuffer3)
            
            // Processar saídas
            val dets1 = processOutput(outputBuffer1, MODEL_1_FEATURES, "M1")
            val dets2 = processOutput(outputBuffer2, MODEL_2_3_FEATURES, "M2")
            val dets3 = processOutput(outputBuffer3, MODEL_2_3_FEATURES, "M3")
            
            Log.d(TAG, "Detecções: M1=${dets1.size}, M2=${dets2.size}, M3=${dets3.size}")
            
            // Juntar e aplicar NMS
            val allDetections = dets1 + dets2 + dets3
            val nmsDetections = applyNMS(allDetections, IOU_THRESHOLD)
            Log.d(TAG, "Após NMS: ${nmsDetections.size} detecções")
            
            if (nmsDetections.isEmpty()) {
                lastDebugBitmap = drawDebugBitmap(bitmap, emptyList(), emptyList())
                return InferenceResult.empty().copy(inferenceTimeMs = System.currentTimeMillis() - startTime)
            }
            
            // SEPARAR CANAL E PRINCIPAIS
            val (channelDigits, mainDigits) = separateChannelDigits(nmsDetections)
            
            val channelReading = channelDigits
                .sortedBy { it.centerX }
                .joinToString("") { it.classId.toString() }
            
            Log.d(TAG, "Canal: '$channelReading' (${channelDigits.size} dígitos)")
            Log.d(TAG, "Principais: ${mainDigits.size} dígitos")
            
            // Construir leitura principal
            val mainReading = mainDigits
                .sortedBy { it.centerX }
                .joinToString("") { it.classId.toString() }
            
            // Confiança média dos principais
            val avgConfidence = if (mainDigits.isNotEmpty()) {
                mainDigits.map { it.confidence }.average().toFloat()
            } else 0f
            
            // Grau
            val grade = when {
                mainDigits.size >= 5 && avgConfidence > 0.7f -> ReadingGrade.A
                mainDigits.size >= 4 && avgConfidence > 0.5f -> ReadingGrade.B
                else -> ReadingGrade.C
            }
            
            // Debug bitmap
            lastDebugBitmap = drawDebugBitmap(bitmap, channelDigits, mainDigits)
            
            val inferenceTime = System.currentTimeMillis() - startTime
            lastInferenceTimeMs = inferenceTime
            
            Log.d(TAG, "=== RESULTADO ===")
            Log.d(TAG, "Canal: $channelReading")
            Log.d(TAG, "Principal: $mainReading")
            Log.d(TAG, "Confiança: ${(avgConfidence * 100).toInt()}%")
            Log.d(TAG, "Grau: $grade")
            
            return InferenceResult(
                detections = nmsDetections,
                reading = mainReading,
                channelReading = channelReading,
                confidence = avgConfidence,
                grade = grade,
                hasChannel = channelDigits.isNotEmpty(),
                channelDetections = channelDigits.size,
                digitDetections = mainDigits.size,
                gapsFilled = 0,
                inferenceTimeMs = inferenceTime,
                isValid = mainDigits.size >= 4 && avgConfidence >= 0.5f
            )
            
        } catch (e: Exception) {
            Log.e(TAG, "Erro na inferência", e)
            return InferenceResult.empty()
        }
    }
    
    // ================================================================
    // PROCESSAMENTO DE OUTPUT
    // ================================================================
    
    private fun processOutput(
        output: Array<Array<FloatArray>>,
        numFeatures: Int,
        modelName: String
    ): List<Detection> {
        val detections = mutableListOf<Detection>()
        val data = output[0]
        val numClasses = numFeatures - 4
        
        for (i in 0 until NUM_DETECTIONS) {
            val xCenter = data[0][i]
            val yCenter = data[1][i]
            val width = data[2][i]
            val height = data[3][i]
            
            // Encontrar classe com maior score (só dígitos 0-9)
            var maxScore = 0f
            var maxClassIdx = 0
            for (c in 0 until minOf(numClasses, 10)) {
                val score = data[4 + c][i]
                if (score > maxScore) {
                    maxScore = score
                    maxClassIdx = c
                }
            }
            
            if (maxScore < CONFIDENCE_THRESHOLD) continue
            if (width <= 0 || height <= 0 || width > INPUT_SIZE || height > INPUT_SIZE) continue
            
            val left = ((xCenter - width / 2) / INPUT_SIZE).coerceIn(0f, 1f)
            val top = ((yCenter - height / 2) / INPUT_SIZE).coerceIn(0f, 1f)
            val right = ((xCenter + width / 2) / INPUT_SIZE).coerceIn(0f, 1f)
            val bottom = ((yCenter + height / 2) / INPUT_SIZE).coerceIn(0f, 1f)
            
            if (right > left && bottom > top) {
                detections.add(Detection(
                    classId = maxClassIdx,
                    confidence = maxScore,
                    boundingBox = RectF(left, top, right, bottom)
                ))
            }
        }
        
        return detections
    }
    
    // ================================================================
    // NMS
    // ================================================================
    
    private fun applyNMS(detections: List<Detection>, threshold: Float): List<Detection> {
        if (detections.isEmpty()) return emptyList()
        
        val sorted = detections.sortedByDescending { it.confidence }.toMutableList()
        val result = mutableListOf<Detection>()
        
        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            result.add(best)
            
            sorted.removeAll { other ->
                calculateIoU(best.boundingBox, other.boundingBox) > threshold
            }
        }
        
        return result
    }
    
    private fun calculateIoU(box1: RectF, box2: RectF): Float {
        val left = max(box1.left, box2.left)
        val top = max(box1.top, box2.top)
        val right = min(box1.right, box2.right)
        val bottom = min(box1.bottom, box2.bottom)
        
        if (left >= right || top >= bottom) return 0f
        
        val intersection = (right - left) * (bottom - top)
        val area1 = box1.width() * box1.height()
        val area2 = box2.width() * box2.height()
        val union = area1 + area2 - intersection
        
        return if (union > 0) intersection / union else 0f
    }
    
    // ================================================================
    // SEPARAÇÃO CANAL/PRINCIPAIS (lógica do Python)
    // ================================================================
    
    private fun separateChannelDigits(detections: List<Detection>): Pair<List<Detection>, List<Detection>> {
        if (detections.size < 3) {
            Log.d(TAG, "Poucos dígitos (${detections.size}), sem separação de canal")
            return Pair(emptyList(), detections)
        }
        
        val sorted = detections.sortedBy { it.centerX }
        
        // Calcular P75 da altura (percentil 75)
        val heights = sorted.map { it.boundingBox.height() }.sorted()
        val p75Index = ((heights.size - 1) * 0.75).toInt().coerceIn(0, heights.size - 1)
        val p75Height = heights[p75Index]
        
        Log.d(TAG, "P75 altura: $p75Height")
        
        // Calcular espaçamentos entre dígitos consecutivos
        val spacings = mutableListOf<Float>()
        for (i in 0 until sorted.size - 1) {
            spacings.add(sorted[i + 1].centerX - sorted[i].centerX)
        }
        val medianSpacing = if (spacings.isNotEmpty()) {
            spacings.sorted()[spacings.size / 2]
        } else 0f
        
        Log.d(TAG, "Mediana espaçamento: $medianSpacing")
        
        // Encontrar separador do canal
        var channelEndIdx = 0
        
        // MÉTODO 1: Gap grande no espaçamento (>1.4x mediana)
        for (i in 0 until minOf(MAX_CHANNEL_DIGITS, sorted.size - 1)) {
            val spacing = sorted[i + 1].centerX - sorted[i].centerX
            if (medianSpacing > 0 && spacing > SPACING_MULTIPLIER * medianSpacing) {
                channelEndIdx = i + 1
                Log.d(TAG, "Separador por espaçamento no idx $i (spacing=$spacing > ${SPACING_MULTIPLIER * medianSpacing})")
                break
            }
        }
        
        // MÉTODO 2: Altura menor que 75% do P75
        if (channelEndIdx == 0) {
            for (i in 0 until minOf(MAX_CHANNEL_DIGITS, sorted.size)) {
                val heightRatio = sorted[i].boundingBox.height() / p75Height
                if (heightRatio < HEIGHT_RATIO_THRESHOLD) {
                    channelEndIdx = i + 1
                    // Continuar enquanto os próximos também forem pequenos
                    while (channelEndIdx < sorted.size &&
                           channelEndIdx < MAX_CHANNEL_DIGITS &&
                           sorted[channelEndIdx].boundingBox.height() / p75Height < HEIGHT_RATIO_THRESHOLD) {
                        channelEndIdx++
                    }
                    Log.d(TAG, "Separador por altura no idx 0-$channelEndIdx (ratio=$heightRatio < $HEIGHT_RATIO_THRESHOLD)")
                    break
                }
            }
        }
        
        // MÉTODO 3: Combinação altura + espaçamento
        if (channelEndIdx == 0 && medianSpacing > 0) {
            for (i in 0 until minOf(MAX_CHANNEL_DIGITS, sorted.size - 1)) {
                val heightRatio = sorted[i].boundingBox.height() / p75Height
                val spacing = sorted[i + 1].centerX - sorted[i].centerX
                
                if (heightRatio < HEIGHT_RATIO_THRESHOLD * 0.9f && spacing > 1.5f * medianSpacing) {
                    channelEndIdx = i + 1
                    Log.d(TAG, "Separador combinado no idx $i")
                    break
                }
            }
        }
        
        // Separar
        return if (channelEndIdx > 0 && channelEndIdx < sorted.size) {
            val channel = sorted.subList(0, channelEndIdx)
            val main = sorted.subList(channelEndIdx, sorted.size)
            Log.d(TAG, "Separação: canal=${channel.size}, principais=${main.size}")
            Pair(channel, main)
        } else {
            Log.d(TAG, "Sem separação de canal detectada")
            Pair(emptyList(), sorted)
        }
    }
    
    // ================================================================
    // DEBUG BITMAP
    // ================================================================
    
    private fun drawDebugBitmap(
        original: Bitmap,
        channelDigits: List<Detection>,
        mainDigits: List<Detection>
    ): Bitmap {
        val bitmap = original.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(bitmap)
        
        val channelPaint = Paint().apply {
            style = Paint.Style.STROKE
            strokeWidth = 4f
            color = Color.CYAN
        }
        
        val mainPaint = Paint().apply {
            style = Paint.Style.STROKE
            strokeWidth = 4f
            color = Color.GREEN
        }
        
        val textPaint = Paint().apply {
            color = Color.WHITE
            textSize = 28f
            setShadowLayer(3f, 2f, 2f, Color.BLACK)
        }
        
        val bgPaint = Paint().apply {
            color = Color.argb(180, 0, 0, 0)
            style = Paint.Style.FILL
        }
        
        // Desenhar dígitos do CANAL (CYAN)
        for (det in channelDigits) {
            val left = det.boundingBox.left * bitmap.width
            val top = det.boundingBox.top * bitmap.height
            val right = det.boundingBox.right * bitmap.width
            val bottom = det.boundingBox.bottom * bitmap.height
            
            canvas.drawRect(left, top, right, bottom, channelPaint)
            
            val label = "CH:${det.classId} ${(det.confidence * 100).toInt()}%"
            canvas.drawRect(left, top - 35, left + textPaint.measureText(label) + 10, top, bgPaint)
            canvas.drawText(label, left + 5, top - 10, textPaint.apply { color = Color.CYAN })
        }
        
        // Desenhar dígitos PRINCIPAIS (GREEN)
        for (det in mainDigits) {
            val left = det.boundingBox.left * bitmap.width
            val top = det.boundingBox.top * bitmap.height
            val right = det.boundingBox.right * bitmap.width
            val bottom = det.boundingBox.bottom * bitmap.height
            
            canvas.drawRect(left, top, right, bottom, mainPaint)
            
            val label = "${det.classId} ${(det.confidence * 100).toInt()}%"
            canvas.drawRect(left, top - 35, left + textPaint.measureText(label) + 10, top, bgPaint)
            canvas.drawText(label, left + 5, top - 10, textPaint.apply { color = Color.GREEN })
        }
        
        // Info no topo
        val infoBg = Paint().apply {
            color = Color.argb(200, 0, 0, 0)
        }
        canvas.drawRect(0f, 0f, bitmap.width.toFloat(), 80f, infoBg)
        
        val channelStr = channelDigits.sortedBy { it.centerX }.joinToString("") { it.classId.toString() }
        val mainStr = mainDigits.sortedBy { it.centerX }.joinToString("") { it.classId.toString() }
        
        canvas.drawText("Canal: $channelStr", 20f, 30f, Paint().apply {
            color = Color.CYAN; textSize = 28f; isFakeBoldText = true
        })
        canvas.drawText("Principal: $mainStr", 20f, 60f, Paint().apply {
            color = Color.GREEN; textSize = 28f; isFakeBoldText = true
        })
        
        // Stats no canto direito
        val statsX = bitmap.width - 150f
        canvas.drawText("CH: ${channelDigits.size}", statsX, 30f, Paint().apply {
            color = Color.CYAN; textSize = 24f
        })
        canvas.drawText("Main: ${mainDigits.size}", statsX, 60f, Paint().apply {
            color = Color.GREEN; textSize = 24f
        })
        
        return bitmap
    }
    
    // ================================================================
    // PÚBLICO
    // ================================================================
    
    fun getLastLatencyMs(): Long = lastInferenceTimeMs
    fun isGpuEnabled(): Boolean = gpuDelegate != null && deviceConfig.useGPU
    fun getDeviceConfig(): DeviceConfig = deviceConfig
    
    fun release() {
        interpreter1?.close()
        interpreter2?.close()
        interpreter3?.close()
        gpuDelegate?.close()
        lastDebugBitmap?.recycle()
        
        interpreter1 = null
        interpreter2 = null
        interpreter3 = null
        gpuDelegate = null
        lastDebugBitmap = null
        
        isInitialized = false
        _state = InferenceState.Uninitialized
    }
}
