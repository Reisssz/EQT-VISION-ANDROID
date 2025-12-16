package com.eqtl.vision.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import com.eqtl.vision.model.Detection
import com.eqtl.vision.model.ReadingGrade

/**
 * View customizada para desenhar overlay de detecções sobre o preview da câmera
 */
class DetectionOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {
    
    companion object {
        // Cores para diferentes níveis de confiança
        private const val COLOR_HIGH_CONF = 0xFF4CAF50.toInt()    // Verde
        private const val COLOR_MED_CONF = 0xFFFF9800.toInt()     // Laranja
        private const val COLOR_LOW_CONF = 0xFFF44336.toInt()     // Vermelho
        private const val COLOR_CHANNEL = 0xFF2196F3.toInt()      // Azul
        private const val COLOR_GAP = 0xFF9E9E9E.toInt()          // Cinza
        
        // Thresholds
        private const val HIGH_CONF_THRESHOLD = 0.8f
        private const val MED_CONF_THRESHOLD = 0.6f
    }
    
    // Lista de detecções para desenhar
    private var detections: List<Detection> = emptyList()
    private var readingGrade: ReadingGrade? = null
    
    // Paints para desenho
    private val boxPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 4f
        isAntiAlias = true
    }
    
    private val fillPaint = Paint().apply {
        style = Paint.Style.FILL
        isAntiAlias = true
    }
    
    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 32f
        isAntiAlias = true
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
        setShadowLayer(2f, 1f, 1f, Color.BLACK)
    }
    
    private val labelBackgroundPaint = Paint().apply {
        style = Paint.Style.FILL
        isAntiAlias = true
    }
    
    // Retângulos reutilizáveis para evitar alocações
    private val tempRect = RectF()
    private val labelRect = RectF()
    
    /**
     * Define as detecções a serem desenhadas
     */
    fun setDetections(detections: List<Detection>, grade: ReadingGrade? = null) {
        this.detections = detections
        this.readingGrade = grade
        invalidate()
    }
    
    /**
     * Limpa as detecções
     */
    fun clearDetections() {
        detections = emptyList()
        readingGrade = null
        invalidate()
    }
    
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        
        if (detections.isEmpty()) return
        
        val viewWidth = width.toFloat()
        val viewHeight = height.toFloat()
        
        for (detection in detections) {
            drawDetection(canvas, detection, viewWidth, viewHeight)
        }
    }
    
    /**
     * Desenha uma única detecção
     */
    private fun drawDetection(
        canvas: Canvas,
        detection: Detection,
        viewWidth: Float,
        viewHeight: Float
    ) {
        // Converter coordenadas normalizadas para pixels
        tempRect.set(
            detection.boundingBox.left * viewWidth,
            detection.boundingBox.top * viewHeight,
            detection.boundingBox.right * viewWidth,
            detection.boundingBox.bottom * viewHeight
        )
        
        // Determinar cor baseada na confiança e tipo
        val color = getColorForDetection(detection)
        boxPaint.color = color
        labelBackgroundPaint.color = color
        
        // Desenhar bounding box
        canvas.drawRoundRect(tempRect, 8f, 8f, boxPaint)
        
        // Desenhar preenchimento semi-transparente
        fillPaint.color = Color.argb(30, Color.red(color), Color.green(color), Color.blue(color))
        canvas.drawRoundRect(tempRect, 8f, 8f, fillPaint)
        
        // Desenhar label
        drawLabel(canvas, detection, tempRect)
        
        // Desenhar indicador de votos do ensemble
        if (detection.modelVotes > 1) {
            drawVotesIndicator(canvas, detection.modelVotes, tempRect)
        }
    }
    
    /**
     * Obtém a cor apropriada para uma detecção
     */
    private fun getColorForDetection(detection: Detection): Int {
        // Canal tem cor especial
        if (detection.classId == 10) return COLOR_CHANNEL
        
        // Gap tem cor especial
        if (detection.isGapFilled) return COLOR_GAP
        
        // Cor baseada na confiança
        return when {
            detection.confidence >= HIGH_CONF_THRESHOLD -> COLOR_HIGH_CONF
            detection.confidence >= MED_CONF_THRESHOLD -> COLOR_MED_CONF
            else -> COLOR_LOW_CONF
        }
    }
    
    /**
     * Desenha o label da detecção
     */
    private fun drawLabel(canvas: Canvas, detection: Detection, boxRect: RectF) {
        val label = if (detection.isGapFilled) {
            "?"
        } else if (detection.classId == 10) {
            "C"  // Canal
        } else {
            detection.classId.toString()
        }
        
        val confidence = "${(detection.confidence * 100).toInt()}%"
        
        // Medir texto
        val textWidth = textPaint.measureText(label) + 20
        val textHeight = textPaint.textSize + 10
        
        // Posicionar label acima da box
        labelRect.set(
            boxRect.centerX() - textWidth / 2,
            boxRect.top - textHeight - 4,
            boxRect.centerX() + textWidth / 2,
            boxRect.top - 4
        )
        
        // Ajustar se sair da tela
        if (labelRect.top < 0) {
            labelRect.offset(0f, boxRect.height() + textHeight + 8)
        }
        
        // Desenhar background do label
        canvas.drawRoundRect(labelRect, 4f, 4f, labelBackgroundPaint)
        
        // Desenhar texto do label
        canvas.drawText(
            label,
            labelRect.centerX(),
            labelRect.centerY() + textPaint.textSize / 3,
            textPaint
        )
    }
    
    /**
     * Desenha indicador de votos do ensemble
     */
    private fun drawVotesIndicator(canvas: Canvas, votes: Int, boxRect: RectF) {
        val indicatorPaint = Paint().apply {
            color = Color.WHITE
            textSize = 20f
            isAntiAlias = true
            textAlign = Paint.Align.CENTER
        }
        
        val x = boxRect.right - 15
        val y = boxRect.bottom - 5
        
        // Círculo de fundo
        val bgPaint = Paint().apply {
            color = Color.argb(180, 0, 0, 0)
            style = Paint.Style.FILL
            isAntiAlias = true
        }
        canvas.drawCircle(x, y - 8, 12f, bgPaint)
        
        // Número de votos
        canvas.drawText(votes.toString(), x, y, indicatorPaint)
    }
    
    /**
     * Desenha ROI (Region of Interest) se configurado
     */
    @Suppress("unused")
    fun drawROI(canvas: Canvas, roi: RectF, viewWidth: Float, viewHeight: Float) {
        val roiPaint = Paint().apply {
            color = Color.argb(100, 255, 255, 255)
            style = Paint.Style.STROKE
            strokeWidth = 2f
            pathEffect = android.graphics.DashPathEffect(floatArrayOf(10f, 10f), 0f)
        }
        
        tempRect.set(
            roi.left * viewWidth,
            roi.top * viewHeight,
            roi.right * viewWidth,
            roi.bottom * viewHeight
        )
        
        canvas.drawRect(tempRect, roiPaint)
    }
}
