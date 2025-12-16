package com.eqtl.vision.inference

import android.graphics.Bitmap
import android.graphics.RectF
import com.eqtl.vision.model.Detection
import com.eqtl.vision.model.InferenceConfig
import com.eqtl.vision.model.InferenceResult
import com.eqtl.vision.model.ReadingGrade
import com.eqtl.vision.utils.ImageUtils
import com.eqtl.vision.utils.NMS
import java.nio.ByteBuffer
import kotlin.math.abs

/**
 * Processador de pré e pós-processamento para inferência YOLO
 */
class PrePostProcessor(
    private val config: InferenceConfig = InferenceConfig()
) {
    
    /**
     * Pré-processa bitmap para entrada do modelo
     */
    fun preprocessImage(bitmap: Bitmap): ByteBuffer {
        return ImageUtils.bitmapToYoloInput(
            bitmap = bitmap,
            inputSize = config.inputSize,
            channelFirst = false  // NHWC format
        )
    }
    
    /**
     * Pré-processa com letterbox para manter aspect ratio
     */
    fun preprocessWithLetterbox(bitmap: Bitmap): Pair<ByteBuffer, FloatArray> {
        val (letterboxed, params) = ImageUtils.letterboxResize(bitmap, config.inputSize)
        val buffer = ImageUtils.bitmapToYoloInput(letterboxed, config.inputSize)
        return Pair(buffer, params)
    }
    
    /**
     * Processa saída do modelo YOLO
     * Formato esperado: [1, num_detections, 16] onde 16 = 4(bbox) + 1(obj_conf) + 11(classes)
     * Ou formato alternativo: [1, 16, 8400] (transposed)
     */
    fun processYoloOutput(
        output: Array<Array<FloatArray>>,
        imageWidth: Int,
        imageHeight: Int,
        letterboxParams: FloatArray? = null
    ): List<Detection> {
        val detections = mutableListOf<Detection>()
        
        // Assumir formato [1, num_detections, 16]
        val predictions = output[0]
        
        for (prediction in predictions) {
            if (prediction.size < 5 + config.numClasses) continue
            
            // Extrair bounding box (x_center, y_center, width, height)
            val xCenter = prediction[0]
            val yCenter = prediction[1]
            val width = prediction[2]
            val height = prediction[3]
            
            // Objectness confidence (se presente) ou usar max class conf
            val objConf = if (prediction.size > 4 + config.numClasses) {
                prediction[4]
            } else {
                1.0f
            }
            
            // Encontrar classe com maior confiança
            var maxClassConf = 0f
            var maxClassIdx = 0
            
            val classStartIdx = if (prediction.size > 4 + config.numClasses) 5 else 4
            
            for (c in 0 until config.numClasses) {
                val classConf = prediction[classStartIdx + c]
                if (classConf > maxClassConf) {
                    maxClassConf = classConf
                    maxClassIdx = c
                }
            }
            
            // Confiança final = objectness * class_conf
            val confidence = objConf * maxClassConf
            
            if (confidence < config.confidenceThreshold) continue
            
            // Converter para coordenadas de bounding box
            var left = (xCenter - width / 2)
            var top = (yCenter - height / 2)
            var right = (xCenter + width / 2)
            var bottom = (yCenter + height / 2)
            
            // Reverter letterbox se aplicado
            if (letterboxParams != null) {
                val scale = letterboxParams[0]
                val padX = letterboxParams[1]
                val padY = letterboxParams[2]
                
                left = (left - padX) / scale
                top = (top - padY) / scale
                right = (right - padX) / scale
                bottom = (bottom - padY) / scale
            }
            
            // Normalizar para [0, 1]
            left /= imageWidth
            top /= imageHeight
            right /= imageWidth
            bottom /= imageHeight
            
            // Clamp valores
            left = left.coerceIn(0f, 1f)
            top = top.coerceIn(0f, 1f)
            right = right.coerceIn(0f, 1f)
            bottom = bottom.coerceIn(0f, 1f)
            
            if (right > left && bottom > top) {
                detections.add(
                    Detection(
                        classId = maxClassIdx,
                        confidence = confidence,
                        boundingBox = RectF(left, top, right, bottom)
                    )
                )
            }
        }
        
        return detections
    }
    
    /**
     * Processa saída em formato transposto [1, 16, 8400]
     */
    fun processYoloOutputTransposed(
        output: Array<Array<FloatArray>>,
        imageWidth: Int,
        imageHeight: Int
    ): List<Detection> {
        val detections = mutableListOf<Detection>()
        
        val data = output[0]  // [16, 8400]
        val numPredictions = data[0].size
        
        for (i in 0 until numPredictions) {
            val xCenter = data[0][i]
            val yCenter = data[1][i]
            val width = data[2][i]
            val height = data[3][i]
            
            // Encontrar classe com maior confiança
            var maxClassConf = 0f
            var maxClassIdx = 0
            
            for (c in 0 until config.numClasses) {
                val classConf = data[4 + c][i]
                if (classConf > maxClassConf) {
                    maxClassConf = classConf
                    maxClassIdx = c
                }
            }
            
            if (maxClassConf < config.confidenceThreshold) continue
            
            // Converter coordenadas
            var left = (xCenter - width / 2) / config.inputSize
            var top = (yCenter - height / 2) / config.inputSize
            var right = (xCenter + width / 2) / config.inputSize
            var bottom = (yCenter + height / 2) / config.inputSize
            
            left = left.coerceIn(0f, 1f)
            top = top.coerceIn(0f, 1f)
            right = right.coerceIn(0f, 1f)
            bottom = bottom.coerceIn(0f, 1f)
            
            if (right > left && bottom > top) {
                detections.add(
                    Detection(
                        classId = maxClassIdx,
                        confidence = maxClassConf,
                        boundingBox = RectF(left, top, right, bottom)
                    )
                )
            }
        }
        
        return detections
    }
    
    /**
     * Funde detecções de múltiplos modelos (ensemble)
     */
    fun fuseEnsembleDetections(
        detections1: List<Detection>,
        detections2: List<Detection>,
        detections3: List<Detection>
    ): List<Detection> {
        val allDetections = detections1 + detections2 + detections3
        
        if (allDetections.isEmpty()) return emptyList()
        
        // Aplicar NMS com fusão
        return NMS.applyWithFusion(allDetections, config.iouThreshold)
    }
    
    /**
     * Pós-processa detecções para gerar resultado final
     */
    fun postProcess(
        detections: List<Detection>,
        inferenceTimeMs: Long
    ): InferenceResult {
        if (detections.isEmpty()) {
            return InferenceResult.empty().copy(inferenceTimeMs = inferenceTimeMs)
        }
        
        // Aplicar NMS
        val nmsDetections = NMS.applyPerClass(detections, config.iouThreshold)
        
        // Separar dígitos e canais
        val digitDetections = nmsDetections.filter { it.isDigit }
        val channelDetections = nmsDetections.filter { it.isChannel }
        
        // Ordenar dígitos da esquerda para direita
        val sortedDigits = digitDetections.sortedBy { it.centerX }
        
        // Detectar e preencher gaps
        val (processedDigits, gapsFilled) = if (config.gapDetectionEnabled) {
            detectAndFillGaps(sortedDigits)
        } else {
            Pair(sortedDigits, 0)
        }
        
        // Construir leitura
        val reading = buildReading(processedDigits)
        
        // Calcular confiança média
        val avgConfidence = if (processedDigits.isNotEmpty()) {
            processedDigits.map { it.confidence }.average().toFloat()
        } else {
            0f
        }
        
        // Determinar grau
        val grade = calculateGrade(avgConfidence, processedDigits, channelDetections)
        
        // Validar leitura
        val isValid = validateReading(reading, processedDigits, channelDetections)
        
        return InferenceResult(
            detections = nmsDetections,
            reading = reading,
            confidence = avgConfidence,
            grade = grade,
            hasChannel = channelDetections.isNotEmpty(),
            channelDetections = channelDetections.size,
            digitDetections = processedDigits.size,
            gapsFilled = gapsFilled,
            inferenceTimeMs = inferenceTimeMs,
            isValid = isValid,
            channelReading = TODO()
        )
    }
    
    /**
     * Detecta gaps entre dígitos e tenta preenchê-los
     */
    private fun detectAndFillGaps(
        sortedDigits: List<Detection>
    ): Pair<List<Detection>, Int> {
        if (sortedDigits.size < 2) return Pair(sortedDigits, 0)
        
        val result = sortedDigits.toMutableList()
        var gapsFilled = 0
        
        // Calcular espaçamento médio entre dígitos
        val spacings = mutableListOf<Float>()
        for (i in 0 until sortedDigits.size - 1) {
            val spacing = sortedDigits[i + 1].centerX - sortedDigits[i].centerX
            spacings.add(spacing)
        }
        
        val avgSpacing = spacings.average().toFloat()
        val avgWidth = sortedDigits.map { it.width }.average().toFloat()
        
        // Detectar gaps (espaços > 1.5x o espaçamento médio)
        val gaps = mutableListOf<Int>()
        for (i in spacings.indices) {
            if (spacings[i] > avgSpacing * 1.5f) {
                gaps.add(i)
            }
        }
        
        // Preencher gaps com placeholder
        for (gapIndex in gaps.reversed()) {
            val leftDigit = result[gapIndex]
            val rightDigit = result[gapIndex + 1]
            
            // Criar detecção de placeholder
            val gapX = (leftDigit.centerX + rightDigit.centerX) / 2
            val gapY = (leftDigit.centerY + rightDigit.centerY) / 2
            
            val placeholder = Detection(
                classId = -1,  // Placeholder
                confidence = 0f,
                boundingBox = RectF(
                    gapX - avgWidth / 2,
                    gapY - avgWidth / 2,
                    gapX + avgWidth / 2,
                    gapY + avgWidth / 2
                ),
                isGapFilled = true
            )
            
            result.add(gapIndex + 1, placeholder)
            gapsFilled++
        }
        
        return Pair(result, gapsFilled)
    }
    
    /**
     * Constrói a string de leitura a partir das detecções
     */
    private fun buildReading(sortedDigits: List<Detection>): String {
        return sortedDigits.map { detection ->
            if (detection.isGapFilled || detection.classId < 0) {
                "?"
            } else {
                detection.classId.toString()
            }
        }.joinToString("")
    }
    
    /**
     * Calcula o grau de qualidade da leitura
     */
    private fun calculateGrade(
        avgConfidence: Float,
        digits: List<Detection>,
        channels: List<Detection>
    ): ReadingGrade {
        // Critérios para grau A:
        // - Confiança média >= 85%
        // - Pelo menos 4 dígitos
        // - Pelo menos 1 canal detectado
        // - Nenhum gap
        
        val hasEnoughDigits = digits.size >= config.minDigitsRequired
        val hasChannel = channels.isNotEmpty()
        val noGaps = digits.none { it.isGapFilled }
        
        return when {
            avgConfidence >= 0.85f && hasEnoughDigits && hasChannel && noGaps -> ReadingGrade.A
            avgConfidence >= 0.70f && hasEnoughDigits -> ReadingGrade.B
            else -> ReadingGrade.C
        }
    }
    
    /**
     * Valida se a leitura é válida
     */
    private fun validateReading(
        reading: String,
        digits: List<Detection>,
        channels: List<Detection>
    ): Boolean {
        // Requisitos mínimos:
        // 1. Pelo menos N dígitos
        // 2. Confiança mínima
        // 3. Sem muitos gaps
        
        if (digits.size < config.minDigitsRequired) return false
        
        val avgConf = digits.map { it.confidence }.average()
        if (avgConf < 0.5) return false  // Confiança muito baixa
        
        val gapCount = reading.count { it == '?' }
        if (gapCount > 2) return false  // Muitos gaps
        
        // Verificar consistência espacial
        if (!checkSpatialConsistency(digits)) return false
        
        return true
    }
    
    /**
     * Verifica consistência espacial dos dígitos
     */
    private fun checkSpatialConsistency(digits: List<Detection>): Boolean {
        if (digits.size < 2) return true
        
        // Verificar se os dígitos estão aproximadamente alinhados
        val avgY = digits.map { it.centerY }.average().toFloat()
        val maxYDeviation = digits.maxOf { abs(it.centerY - avgY) }
        
        // Se desvio vertical > 20% da altura média, não é consistente
        val avgHeight = digits.map { it.height }.average().toFloat()
        if (maxYDeviation > avgHeight * 0.5f) return false
        
        // Verificar se os tamanhos são similares
        val avgWidth = digits.map { it.width }.average().toFloat()
        val widthVariation = digits.maxOf { abs(it.width - avgWidth) } / avgWidth
        if (widthVariation > 0.5f) return false
        
        return true
    }
    
    /**
     * Limita número máximo de detecções
     */
    fun limitDetections(detections: List<Detection>): List<Detection> {
        return if (detections.size > config.maxDetections) {
            detections.sortedByDescending { it.confidence }.take(config.maxDetections)
        } else {
            detections
        }
    }
}
