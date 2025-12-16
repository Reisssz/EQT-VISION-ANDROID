package com.eqtl.vision.utils

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Utilitários para processamento de imagens
 */
object ImageUtils {
    
    /**
     * Converte ImageProxy (CameraX) para Bitmap
     */
    fun imageProxyToBitmap(image: ImageProxy): Bitmap? {
        return when (image.format) {
            ImageFormat.YUV_420_888 -> yuv420ToBitmap(image)
            ImageFormat.JPEG -> jpegToBitmap(image)
            else -> null
        }
    }
    
    /**
     * Converte YUV_420_888 para Bitmap
     */
    private fun yuv420ToBitmap(image: ImageProxy): Bitmap? {
        val nv21 = yuv420ToNv21(image)
        val yuvImage = YuvImage(
            nv21,
            ImageFormat.NV21,
            image.width,
            image.height,
            null
        )
        
        val out = ByteArrayOutputStream()
        yuvImage.compressToJpeg(
            Rect(0, 0, image.width, image.height),
            90,
            out
        )
        
        val imageBytes = out.toByteArray()
        var bitmap = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
        
        // Rotacionar se necessário
        if (image.imageInfo.rotationDegrees != 0) {
            bitmap = rotateBitmap(bitmap, image.imageInfo.rotationDegrees.toFloat())
        }
        
        return bitmap
    }
    
    /**
     * Converte YUV_420_888 para NV21
     */
    private fun yuv420ToNv21(image: ImageProxy): ByteArray {
        val yBuffer = image.planes[0].buffer
        val uBuffer = image.planes[1].buffer
        val vBuffer = image.planes[2].buffer
        
        val ySize = yBuffer.remaining()
        val uSize = uBuffer.remaining()
        val vSize = vBuffer.remaining()
        
        val nv21 = ByteArray(ySize + uSize + vSize)
        
        // Y plane
        yBuffer.get(nv21, 0, ySize)
        
        // VU planes interleaved
        vBuffer.get(nv21, ySize, vSize)
        uBuffer.get(nv21, ySize + vSize, uSize)
        
        return nv21
    }
    
    /**
     * Converte JPEG para Bitmap
     */
    private fun jpegToBitmap(image: ImageProxy): Bitmap? {
        val buffer = image.planes[0].buffer
        val bytes = ByteArray(buffer.remaining())
        buffer.get(bytes)
        
        var bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        
        if (image.imageInfo.rotationDegrees != 0) {
            bitmap = rotateBitmap(bitmap, image.imageInfo.rotationDegrees.toFloat())
        }
        
        return bitmap
    }
    
    /**
     * Rotaciona um Bitmap
     */
    fun rotateBitmap(bitmap: Bitmap, degrees: Float): Bitmap {
        if (degrees == 0f) return bitmap
        
        val matrix = Matrix()
        matrix.postRotate(degrees)
        
        return Bitmap.createBitmap(
            bitmap, 0, 0,
            bitmap.width, bitmap.height,
            matrix, true
        )
    }
    
    /**
     * Redimensiona Bitmap para o tamanho de entrada do modelo
     */
    fun resizeBitmap(bitmap: Bitmap, targetSize: Int): Bitmap {
        return Bitmap.createScaledBitmap(bitmap, targetSize, targetSize, true)
    }
    
    /**
     * Recorta região de interesse (ROI) do bitmap
     */
    fun cropToROI(bitmap: Bitmap, roi: Rect): Bitmap {
        // Garantir que ROI está dentro dos limites
        val left = roi.left.coerceIn(0, bitmap.width - 1)
        val top = roi.top.coerceIn(0, bitmap.height - 1)
        val right = roi.right.coerceIn(left + 1, bitmap.width)
        val bottom = roi.bottom.coerceIn(top + 1, bitmap.height)
        
        return Bitmap.createBitmap(
            bitmap, left, top,
            right - left, bottom - top
        )
    }
    
    /**
     * Prepara bitmap para inferência TFLite
     * Retorna ByteBuffer com valores normalizados [0, 1]
     */
    fun bitmapToByteBuffer(
        bitmap: Bitmap,
        inputSize: Int,
        normalize: Boolean = true
    ): ByteBuffer {
        // Redimensionar se necessário
        val resized = if (bitmap.width != inputSize || bitmap.height != inputSize) {
            resizeBitmap(bitmap, inputSize)
        } else {
            bitmap
        }
        
        // Criar buffer (FLOAT32: 4 bytes por valor, 3 canais RGB)
        val byteBuffer = ByteBuffer.allocateDirect(4 * inputSize * inputSize * 3)
        byteBuffer.order(ByteOrder.nativeOrder())
        
        val pixels = IntArray(inputSize * inputSize)
        resized.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        
        for (pixel in pixels) {
            val r = (pixel shr 16) and 0xFF
            val g = (pixel shr 8) and 0xFF
            val b = pixel and 0xFF
            
            if (normalize) {
                // Normalizar para [0, 1]
                byteBuffer.putFloat(r / 255f)
                byteBuffer.putFloat(g / 255f)
                byteBuffer.putFloat(b / 255f)
            } else {
                // Valores inteiros como float
                byteBuffer.putFloat(r.toFloat())
                byteBuffer.putFloat(g.toFloat())
                byteBuffer.putFloat(b.toFloat())
            }
        }
        
        byteBuffer.rewind()
        return byteBuffer
    }
    
    /**
     * Prepara bitmap para inferência com normalização YOLO
     * Formato: NCHW ou NHWC dependendo do modelo
     */
    fun bitmapToYoloInput(
        bitmap: Bitmap,
        inputSize: Int,
        channelFirst: Boolean = false
    ): ByteBuffer {
        val resized = if (bitmap.width != inputSize || bitmap.height != inputSize) {
            resizeBitmap(bitmap, inputSize)
        } else {
            bitmap
        }
        
        val byteBuffer = ByteBuffer.allocateDirect(4 * inputSize * inputSize * 3)
        byteBuffer.order(ByteOrder.nativeOrder())
        
        val pixels = IntArray(inputSize * inputSize)
        resized.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        
        if (channelFirst) {
            // NCHW format: todos os R, depois todos os G, depois todos os B
            // Canal R
            for (pixel in pixels) {
                val r = (pixel shr 16) and 0xFF
                byteBuffer.putFloat(r / 255f)
            }
            // Canal G
            for (pixel in pixels) {
                val g = (pixel shr 8) and 0xFF
                byteBuffer.putFloat(g / 255f)
            }
            // Canal B
            for (pixel in pixels) {
                val b = pixel and 0xFF
                byteBuffer.putFloat(b / 255f)
            }
        } else {
            // NHWC format: RGB intercalados
            for (pixel in pixels) {
                val r = (pixel shr 16) and 0xFF
                val g = (pixel shr 8) and 0xFF
                val b = pixel and 0xFF
                
                byteBuffer.putFloat(r / 255f)
                byteBuffer.putFloat(g / 255f)
                byteBuffer.putFloat(b / 255f)
            }
        }
        
        byteBuffer.rewind()
        return byteBuffer
    }
    
    /**
     * Converte coordenadas normalizadas para coordenadas de pixel
     */
    fun normalizedToPixel(
        normalizedX: Float,
        normalizedY: Float,
        imageWidth: Int,
        imageHeight: Int
    ): Pair<Int, Int> {
        val pixelX = (normalizedX * imageWidth).toInt().coerceIn(0, imageWidth - 1)
        val pixelY = (normalizedY * imageHeight).toInt().coerceIn(0, imageHeight - 1)
        return Pair(pixelX, pixelY)
    }
    
    /**
     * Calcula ROI automático baseado na região central
     */
    fun calculateCenterROI(
        imageWidth: Int,
        imageHeight: Int,
        roiWidthPercent: Float = 0.8f,
        roiHeightPercent: Float = 0.4f
    ): Rect {
        val roiWidth = (imageWidth * roiWidthPercent).toInt()
        val roiHeight = (imageHeight * roiHeightPercent).toInt()
        
        val left = (imageWidth - roiWidth) / 2
        val top = (imageHeight - roiHeight) / 2
        
        return Rect(left, top, left + roiWidth, top + roiHeight)
    }
    
    /**
     * Aplica padding letterbox para manter aspect ratio
     */
    fun letterboxResize(
        bitmap: Bitmap,
        targetSize: Int,
        fillColor: Int = 0xFF808080.toInt()
    ): Pair<Bitmap, FloatArray> {
        val srcWidth = bitmap.width
        val srcHeight = bitmap.height
        
        val scale = minOf(
            targetSize.toFloat() / srcWidth,
            targetSize.toFloat() / srcHeight
        )
        
        val newWidth = (srcWidth * scale).toInt()
        val newHeight = (srcHeight * scale).toInt()
        
        val padX = (targetSize - newWidth) / 2
        val padY = (targetSize - newHeight) / 2
        
        // Criar bitmap com padding
        val result = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
        result.eraseColor(fillColor)
        
        val canvas = android.graphics.Canvas(result)
        val scaled = Bitmap.createScaledBitmap(bitmap, newWidth, newHeight, true)
        canvas.drawBitmap(scaled, padX.toFloat(), padY.toFloat(), null)
        
        // Retornar também os parâmetros de transformação
        val transformParams = floatArrayOf(scale, padX.toFloat(), padY.toFloat())
        
        return Pair(result, transformParams)
    }
}
