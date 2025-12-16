package com.eqtl.vision.inference

import android.util.Log
import com.eqtl.vision.model.Detection
import com.eqtl.vision.model.InferenceConfig
import com.eqtl.vision.utils.NMS

/**
 * Gerencia a lógica de ensemble para fusão de detecções de múltiplos modelos
 */
class EnsembleDetector(
    private val config: InferenceConfig = InferenceConfig()
) {
    
    companion object {
        private const val TAG = "EnsembleDetector"
        
        // Estratégias de fusão
        enum class FusionStrategy {
            UNION,           // União de todas as detecções
            INTERSECTION,    // Apenas detecções que aparecem em múltiplos modelos
            WEIGHTED,        // Média ponderada por confiança
            VOTING           // Votação por maioria
        }
    }
    
    private var strategy = FusionStrategy.WEIGHTED
    
    /**
     * Define a estratégia de fusão
     */
    fun setStrategy(strategy: FusionStrategy) {
        this.strategy = strategy
    }
    
    /**
     * Funde detecções de 3 modelos usando a estratégia configurada
     */
    fun fuseDetections(
        detections1: List<Detection>,
        detections2: List<Detection>,
        detections3: List<Detection>
    ): List<Detection> {
        Log.d(TAG, "Fusing detections: M1=${detections1.size}, M2=${detections2.size}, M3=${detections3.size}")
        
        return when (strategy) {
            FusionStrategy.UNION -> fuseUnion(detections1, detections2, detections3)
            FusionStrategy.INTERSECTION -> fuseIntersection(detections1, detections2, detections3)
            FusionStrategy.WEIGHTED -> fuseWeighted(detections1, detections2, detections3)
            FusionStrategy.VOTING -> fuseVoting(detections1, detections2, detections3)
        }
    }
    
    /**
     * Fusão por união: todas as detecções com NMS
     */
    private fun fuseUnion(
        detections1: List<Detection>,
        detections2: List<Detection>,
        detections3: List<Detection>
    ): List<Detection> {
        val allDetections = detections1 + detections2 + detections3
        return NMS.applyPerClass(allDetections, config.iouThreshold)
    }
    
    /**
     * Fusão por interseção: apenas detecções confirmadas por múltiplos modelos
     */
    private fun fuseIntersection(
        detections1: List<Detection>,
        detections2: List<Detection>,
        detections3: List<Detection>
    ): List<Detection> {
        val confirmed = mutableListOf<Detection>()
        
        // Para cada detecção do modelo 1, verificar se existe similar em outros modelos
        for (det1 in detections1) {
            val similar2 = findSimilarDetection(det1, detections2)
            val similar3 = findSimilarDetection(det1, detections3)
            
            // Precisa estar presente em pelo menos 2 modelos
            if (similar2 != null || similar3 != null) {
                val allSimilar = listOfNotNull(det1, similar2, similar3)
                val fused = fuseSimilarDetections(allSimilar)
                confirmed.add(fused)
            }
        }
        
        // Verificar também detecções em M2 e M3 que podem ter sido perdidas em M1
        for (det2 in detections2) {
            val alreadyProcessed = confirmed.any { 
                NMS.calculateIoU(it.boundingBox, det2.boundingBox) > config.iouThreshold 
            }
            if (alreadyProcessed) continue
            
            val similar3 = findSimilarDetection(det2, detections3)
            if (similar3 != null) {
                val fused = fuseSimilarDetections(listOf(det2, similar3))
                confirmed.add(fused)
            }
        }
        
        return NMS.applyPerClass(confirmed, config.iouThreshold)
    }
    
    /**
     * Fusão ponderada: média ponderada pela confiança
     */
    private fun fuseWeighted(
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
     * Fusão por votação: detecções precisam de N votos mínimos
     */
    private fun fuseVoting(
        detections1: List<Detection>,
        detections2: List<Detection>,
        detections3: List<Detection>
    ): List<Detection> {
        val allDetections = detections1 + detections2 + detections3
        val voted = mutableListOf<Detection>()
        val processed = mutableSetOf<Int>()
        
        for (i in allDetections.indices) {
            if (i in processed) continue
            
            val current = allDetections[i]
            val similar = mutableListOf(current)
            
            // Encontrar todas as detecções similares
            for (j in (i + 1) until allDetections.size) {
                if (j in processed) continue
                
                val other = allDetections[j]
                if (other.classId == current.classId &&
                    NMS.calculateIoU(current.boundingBox, other.boundingBox) > config.iouThreshold) {
                    similar.add(other)
                    processed.add(j)
                }
            }
            
            processed.add(i)
            
            // Verificar se tem votos suficientes
            if (similar.size >= config.ensembleMinVotes) {
                val fused = fuseSimilarDetections(similar)
                voted.add(fused)
            }
        }
        
        return voted
    }
    
    /**
     * Encontra detecção similar em outra lista
     */
    private fun findSimilarDetection(
        target: Detection,
        candidates: List<Detection>
    ): Detection? {
        return candidates.find { candidate ->
            candidate.classId == target.classId &&
            NMS.calculateIoU(target.boundingBox, candidate.boundingBox) > config.iouThreshold
        }
    }
    
    /**
     * Funde múltiplas detecções similares em uma única
     */
    private fun fuseSimilarDetections(detections: List<Detection>): Detection {
        if (detections.size == 1) return detections.first().copy(modelVotes = 1)
        
        val totalWeight = detections.sumOf { it.confidence.toDouble() }
        
        // Média ponderada das bounding boxes
        var left = 0f
        var top = 0f
        var right = 0f
        var bottom = 0f
        
        for (det in detections) {
            val weight = det.confidence / totalWeight.toFloat()
            left += det.boundingBox.left * weight
            top += det.boundingBox.top * weight
            right += det.boundingBox.right * weight
            bottom += det.boundingBox.bottom * weight
        }
        
        // Confiança ponderada
        val avgConf = totalWeight.toFloat() / detections.size
        val maxConf = detections.maxOf { it.confidence }
        val boostFactor = 1.0f + (detections.size - 1) * 0.1f  // Boost por mais votos
        val finalConf = (maxConf * 0.6f + avgConf * 0.4f) * boostFactor.coerceAtMost(1.2f)
        
        return Detection(
            classId = detections.first().classId,
            confidence = finalConf.coerceAtMost(1.0f),
            boundingBox = android.graphics.RectF(left, top, right, bottom),
            modelVotes = detections.size,
            isGapFilled = false
        )
    }
    
    /**
     * Analisa concordância entre modelos
     */
    fun analyzeAgreement(
        detections1: List<Detection>,
        detections2: List<Detection>,
        detections3: List<Detection>
    ): EnsembleAgreement {
        var fullAgreement = 0
        var partialAgreement = 0
        var noAgreement = 0
        
        val allDetections = detections1 + detections2 + detections3
        val processed = mutableSetOf<Int>()
        
        for (i in allDetections.indices) {
            if (i in processed) continue
            
            var matches = 1
            
            for (j in (i + 1) until allDetections.size) {
                if (j in processed) continue
                
                if (allDetections[i].classId == allDetections[j].classId &&
                    NMS.calculateIoU(allDetections[i].boundingBox, allDetections[j].boundingBox) > 0.5f) {
                    matches++
                    processed.add(j)
                }
            }
            
            processed.add(i)
            
            when (matches) {
                3 -> fullAgreement++
                2 -> partialAgreement++
                1 -> noAgreement++
            }
        }
        
        return EnsembleAgreement(fullAgreement, partialAgreement, noAgreement)
    }
    
    /**
     * Dados de concordância entre modelos
     */
    data class EnsembleAgreement(
        val fullAgreement: Int,      // 3 modelos concordam
        val partialAgreement: Int,   // 2 modelos concordam
        val noAgreement: Int         // Apenas 1 modelo detectou
    ) {
        val totalDetections: Int get() = fullAgreement + partialAgreement + noAgreement
        val agreementRate: Float get() = 
            if (totalDetections > 0) (fullAgreement + partialAgreement).toFloat() / totalDetections 
            else 0f
    }
}
