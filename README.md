# EQTL Vision - Android Native TFLite Inference

Aplicativo Android nativo para leitura de medidores de energia usando inferência em tempo real com 3 modelos TensorFlow Lite em ensemble.

## 📋 Especificações

| Item | Valor |
|------|-------|
| Linguagem | Kotlin 1.9.20 |
| Min SDK | 24 (Android 7.0) |
| Target SDK | 34 (Android 14) |wq
| TensorFlow Lite | 2.14.0 |
| CameraX | 1.3.1 |

## 🏗️ Estrutura do Projeto

```
app/src/main/
├── assets/                          # ← Coloque os modelos .tflite aqui
│   ├── model1.tflite
│   ├── model2.tflite
│   └── model3.tflite
├── java/com/eqtl/vision/
│   ├── inference/
│   │   ├── TFLiteInferenceService.kt   # Serviço principal de inferência
│   │   ├── EnsembleDetector.kt         # Fusão de detecções dos 3 modelos
│   │   ├── PrePostProcessor.kt         # Pré/pós-processamento YOLO
│   │   └── DeviceOptimizer.kt          # Auto-otimização por dispositivo
│   ├── camera/
│   │   ├── CameraManager.kt            # Integração CameraX
│   │   └── FrameAnalyzer.kt            # Pipeline de análise de frames
│   ├── ui/
│   │   ├── MainActivity.kt             # Activity principal
│   │   └── DetectionOverlayView.kt     # Overlay de detecções
│   ├── utils/
│   │   ├── NMS.kt                      # Non-Maximum Suppression
│   │   └── ImageUtils.kt               # Utilitários de imagem
│   └── model/
│       └── Models.kt                   # Data classes
└── res/
    ├── layout/activity_main.xml
    └── values/
```

## 🚀 Como Usar

### 1. Adicionar os Modelos

Copie seus 3 arquivos `.tflite` para:
```
app/src/main/assets/
├── model1.tflite
├── model2.tflite
└── model3.tflite
```

### 2. Abrir no Android Studio

1. Abra o Android Studio (Arctic Fox ou superior)
2. File → Open → Selecione a pasta `EQTLVisionAndroid`
3. Aguarde o Gradle sync completar

### 3. Compilar e Instalar

```bash
# Via Android Studio
Build → Build Bundle(s) / APK(s) → Build APK(s)

# Ou via linha de comando
./gradlew assembleDebug
```

O APK estará em: `app/build/outputs/apk/debug/app-debug.apk`

### 4. Instalar no Dispositivo

```bash
adb install app/build/outputs/apk/debug/app-debug.apk
```

## ⚙️ Configurações de Inferência

O app detecta automaticamente o nível do dispositivo e ajusta:

| Dispositivo | FPS | Input Size | GPU | Skip Frames |
|-------------|-----|------------|-----|-------------|
| LOW_END (<4GB RAM) | 3 | 416×416 | ❌ | 15 |
| MID_END (4-6GB) | 5 | 640×640 | ✅ | 8 |
| HIGH_END (>6GB) | 10 | 640×640 | ✅ | 3 |

### Parâmetros de Inferência

```kotlin
INPUT_SIZE = 640
NUM_CLASSES = 11        // 0-9 + channel
CONFIDENCE_THRESHOLD = 0.25f
IOU_THRESHOLD = 0.45f
MAX_DETECTIONS = 20
```

## 🎯 Lógica de Ensemble

1. **Execução paralela** dos 3 modelos
2. **Fusão de detecções** com estratégias:
   - WEIGHTED: Média ponderada das confianças
   - UNION: União de todas as detecções
   - VOTING: Detecções com ≥2 votos
3. **NMS por classe** para preservar múltiplos dígitos
4. **Detecção de gaps** em posições faltantes
5. **Validação** da leitura final

## 📊 Sistema de Graus

| Grau | Critérios |
|------|-----------|
| **A** | ≥85% confiança média + channel detectado + sem gaps |
| **B** | ≥70% confiança + mínimo 4 dígitos |
| **C** | Outros casos |

## 🎮 Controles da Interface

- **Toque único** no botão: Captura single-frame
- **Toque longo** no botão: Toggle processamento contínuo
- **Cores das caixas**:
  - 🟢 Verde: Alta confiança (≥85%)
  - 🟠 Laranja: Média confiança (60-85%)
  - 🔴 Vermelho: Baixa confiança (<60%)
  - 🔵 Azul: Channel detectado

## 📱 Requisitos do Dispositivo

- Android 7.0+ (API 24)
- Câmera traseira
- Arquitetura ARM (armeabi-v7a ou arm64-v8a)
- Recomendado: 4GB+ RAM para melhor performance

## 🔧 Solução de Problemas

### "Models not loaded"
- Verifique se os 3 arquivos .tflite estão em `assets/`
- Nomes devem ser exatamente: `model1.tflite`, `model2.tflite`, `model3.tflite`

### Performance baixa
- O app auto-ajusta baseado no dispositivo
- Em dispositivos low-end, FPS será reduzido automaticamente
- GPU delegate pode não funcionar em todos os dispositivos

### Câmera não inicia
- Verifique permissão de câmera nas configurações do app
- Reinicie o app após conceder permissão

## 📄 Licença

Projeto desenvolvido para EQTL Vision - Weblytics

---

**Versão**: 1.0.0  
**Build Target**: Android 14 (API 34)  
**Min Android**: 7.0 (API 24)
# EQT-VISION
# EQT-VISION
# EQT-VISION-ANDROID
