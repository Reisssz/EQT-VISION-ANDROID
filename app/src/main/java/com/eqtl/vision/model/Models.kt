package com.eqtl.vision.model

import android.graphics.RectF

/**
 * Representa uma detecção individual de um dígito
 */
data class Detection(
    val classId: Int,          // 0-9 para dígitos, 10+ para outras classes (canal, etc)
    val confidence: Float,     // Confiança da detecção (0-1)
    val boundingBox: RectF,    // Bounding box normalizada (0-1)
    val modelVotes: Int = 1,   // Número de modelos que concordaram
    val isGapFilled: Boolean = false  // Se foi preenchido por detecção de gap
) {
    val label: String
        get() = when {
            classId in 0..9 -> classId.toString()
            classId == 10 -> "canal"
            classId == 11 -> "outro"
            else -> "?"
        }
    
    val isDigit: Boolean
        get() = classId in 0..9
    
    val isChannel: Boolean
        get() = classId == 10
    
    val centerX: Float
        get() = boundingBox.centerX()
    
    val centerY: Float
        get() = boundingBox.centerY()
    
    val width: Float
        get() = boundingBox.width()
    
    val height: Float
        get() = boundingBox.height()
}

/**
 * Configuração de dispositivo baseada na capacidade
 */
data class DeviceConfig(
    val tier: DeviceTier,
    val targetFps: Int,
    val inputSize: Int,
    val useGPU: Boolean,
    val skipFrames: Int,
    val numThreads: Int
)

/**
 * Níveis de dispositivo
 */
enum class DeviceTier {
    LOW_END,
    MID_END,
    HIGH_END
}

/**
 * Grau de qualidade da leitura
 */
enum class ReadingGrade {
    A,  // Alta confiança (≥85%)
    B,  // Média confiança (≥70%)
    C   // Baixa confiança (<70%)
}

/**
 * Resultado completo da inferência
 */
data class InferenceResult(
    val detections: List<Detection>,      // Todas as detecções
    val reading: String,
    val channelReading: String,  // Leitura final (ex: "12345")
    val confidence: Float,                 // Confiança média (0-1)
    val grade: ReadingGrade,              // Grau de qualidade
    val hasChannel: Boolean,              // Se detectou canal
    val channelDetections: Int,           // Número de canais detectados
    val digitDetections: Int,             // Número de dígitos detectados
    val gapsFilled: Int,                  // Número de gaps preenchidos
    val inferenceTimeMs: Long,            // Tempo de inferência em ms
    val isValid: Boolean                  // Se a leitura é válida
) {
    companion object {
        fun empty() = InferenceResult(
            detections = emptyList(),
            channelReading = "",
            reading = "",
            confidence = 0f,
            grade = ReadingGrade.C,
            hasChannel = false,
            channelDetections = 0,
            digitDetections = 0,
            gapsFilled = 0,
            inferenceTimeMs = 0,
            isValid = false
        )
    }
}

/**
 * Métricas de performance em tempo real
 */
data class PerformanceMetrics(
    val fps: Float,
    val latencyMs: Long,
    val memoryUsageMb: Float,
    val gpuEnabled: Boolean,
    val deviceTier: DeviceTier
)

/**
 * Estado do serviço de inferência
 */
sealed class InferenceState {
    object Uninitialized : InferenceState()
    data class Loading(val progress: Float, val message: String) : InferenceState()
    object Ready : InferenceState()
    data class Error(val message: String) : InferenceState()
}

/**
 * Configurações de inferência
 */
data class InferenceConfig(
    val inputSize: Int = 640,
    val numClasses: Int = 12,  // 0-9 dígitos + canal + outro
    val confidenceThreshold: Float = 0.25f,
    val iouThreshold: Float = 0.45f,
    val maxDetections: Int = 20,
    val minDigitsRequired: Int = 4,
    val maxDigitsExpected: Int = 8,
    val minChannelConfidence: Float = 0.5f,
    val gapDetectionEnabled: Boolean = true,
    val ensembleMinVotes: Int = 2
)
