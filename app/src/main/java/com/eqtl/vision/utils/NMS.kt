package com.eqtl.vision.utils

import android.graphics.RectF
import com.eqtl.vision.model.Detection

/**
 * Implementação de Non-Maximum Suppression para filtrar detecções sobrepostas
 */
object NMS {
    
    /**
     * Aplica NMS nas detecções
     * @param detections Lista de detecções a filtrar
     * @param iouThreshold Limiar de IoU para considerar sobreposição
     * @return Lista filtrada de detecções
     */
    fun apply(
        detections: List<Detection>,
        iouThreshold: Float = 0.45f
    ): List<Detection> {
        if (detections.isEmpty()) return emptyList()
        
        // Ordenar por confiança (descendente)
        val sorted = detections.sortedByDescending { it.confidence }.toMutableList()
        val selected = mutableListOf<Detection>()
        
        while (sorted.isNotEmpty()) {
            // Pegar a detecção com maior confiança
            val best = sorted.removeAt(0)
            selected.add(best)
            
            // Remover detecções com IoU alto em relação à melhor
            sorted.removeAll { detection ->
                calculateIoU(best.boundingBox, detection.boundingBox) > iouThreshold
            }
        }
        
        return selected
    }
    
    /**
     * Aplica NMS por classe (mantém múltiplos dígitos diferentes)
     * @param detections Lista de detecções
     * @param iouThreshold Limiar de IoU
     * @return Lista filtrada mantendo múltiplas classes
     */
    fun applyPerClass(
        detections: List<Detection>,
        iouThreshold: Float = 0.45f
    ): List<Detection> {
        if (detections.isEmpty()) return emptyList()
        
        // Agrupar por classe
        val byClass = detections.groupBy { it.classId }
        
        // Aplicar NMS em cada classe
        return byClass.values.flatMap { classDetections ->
            apply(classDetections, iouThreshold)
        }
    }
    
    /**
     * Aplica NMS com fusão de detecções similares (para ensemble)
     * @param detections Lista de detecções de múltiplos modelos
     * @param iouThreshold Limiar de IoU para considerar mesma detecção
     * @return Lista com detecções fundidas
     */
    fun applyWithFusion(
        detections: List<Detection>,
        iouThreshold: Float = 0.5f
    ): List<Detection> {
        if (detections.isEmpty()) return emptyList()
        
        val sorted = detections.sortedByDescending { it.confidence }.toMutableList()
        val fused = mutableListOf<Detection>()
        
        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            
            // Encontrar detecções similares (mesma classe, IoU alto)
            val similar = sorted.filter { detection ->
                detection.classId == best.classId &&
                calculateIoU(best.boundingBox, detection.boundingBox) > iouThreshold
            }
            
            // Remover as similares da lista
            sorted.removeAll(similar)
            
            // Fundir as detecções similares
            if (similar.isEmpty()) {
                fused.add(best)
            } else {
                val allSimilar = listOf(best) + similar
                val fusedDetection = fuseDetections(allSimilar)
                fused.add(fusedDetection)
            }
        }
        
        return fused
    }
    
    /**
     * Calcula IoU (Intersection over Union) entre duas bounding boxes
     */
    fun calculateIoU(box1: RectF, box2: RectF): Float {
        // Calcular interseção
        val intersectionLeft = maxOf(box1.left, box2.left)
        val intersectionTop = maxOf(box1.top, box2.top)
        val intersectionRight = minOf(box1.right, box2.right)
        val intersectionBottom = minOf(box1.bottom, box2.bottom)
        
        // Verificar se há interseção
        if (intersectionRight <= intersectionLeft || intersectionBottom <= intersectionTop) {
            return 0f
        }
        
        val intersectionArea = (intersectionRight - intersectionLeft) * 
                               (intersectionBottom - intersectionTop)
        
        // Calcular áreas individuais
        val area1 = box1.width() * box1.height()
        val area2 = box2.width() * box2.height()
        
        // IoU = interseção / união
        val unionArea = area1 + area2 - intersectionArea
        
        return if (unionArea > 0) intersectionArea / unionArea else 0f
    }
    
    /**
     * Funde múltiplas detecções em uma única
     * Usa média ponderada pela confiança para a bounding box
     */
    private fun fuseDetections(detections: List<Detection>): Detection {
        if (detections.size == 1) return detections.first()
        
        val totalConfidence = detections.sumOf { it.confidence.toDouble() }
        
        // Média ponderada das bounding boxes
        var left = 0f
        var top = 0f
        var right = 0f
        var bottom = 0f
        
        for (det in detections) {
            val weight = det.confidence / totalConfidence.toFloat()
            left += det.boundingBox.left * weight
            top += det.boundingBox.top * weight
            right += det.boundingBox.right * weight
            bottom += det.boundingBox.bottom * weight
        }
        
        // Confiança média (ou máxima, dependendo da estratégia)
        val avgConfidence = totalConfidence.toFloat() / detections.size
        val maxConfidence = detections.maxOf { it.confidence }
        
        // Usar confiança ponderada: 70% máxima + 30% média
        val finalConfidence = maxConfidence * 0.7f + avgConfidence * 0.3f
        
        return Detection(
            classId = detections.first().classId,
            confidence = finalConfidence,
            boundingBox = RectF(left, top, right, bottom),
            modelVotes = detections.size,
            isGapFilled = false
        )
    }
    
    /**
     * Soft-NMS: reduz confiança ao invés de eliminar
     * Útil para casos onde há dígitos muito próximos
     */
    fun applySoft(
        detections: List<Detection>,
        iouThreshold: Float = 0.3f,
        sigma: Float = 0.5f,
        scoreThreshold: Float = 0.1f
    ): List<Detection> {
        if (detections.isEmpty()) return emptyList()
        
        val result = detections.map { it.copy() }.toMutableList()
        val scores = result.map { it.confidence }.toMutableList()
        
        for (i in result.indices) {
            // Encontrar detecção com maior score atual
            var maxIdx = i
            for (j in i until result.size) {
                if (scores[j] > scores[maxIdx]) {
                    maxIdx = j
                }
            }
            
            // Trocar com posição atual
            if (maxIdx != i) {
                val tempDet = result[i]
                result[i] = result[maxIdx]
                result[maxIdx] = tempDet
                
                val tempScore = scores[i]
                scores[i] = scores[maxIdx]
                scores[maxIdx] = tempScore
            }
            
            // Reduzir scores das detecções sobrepostas
            for (j in (i + 1) until result.size) {
                val iou = calculateIoU(result[i].boundingBox, result[j].boundingBox)
                if (iou > 0) {
                    // Decaimento gaussiano do score
                    val weight = kotlin.math.exp(-(iou * iou) / sigma)
                    scores[j] = scores[j] * weight
                }
            }
        }
        
        // Filtrar por threshold de score
        return result.filterIndexed { index, _ -> 
            scores[index] >= scoreThreshold 
        }.mapIndexed { index, detection ->
            detection.copy(confidence = scores[result.indexOf(detection)])
        }
    }
}
