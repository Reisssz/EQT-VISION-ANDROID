# Assets Directory - TFLite Models

Coloque seus modelos TFLite neste diretório antes de compilar:

## Arquivos Necessários

1. **model1.tflite** - Primeiro modelo do ensemble
2. **model2.tflite** - Segundo modelo do ensemble  
3. **model3.tflite** - Terceiro modelo do ensemble
4. **labels.txt** (opcional) - Classes: 0-9 para dígitos, 10 para channel

## Formato Esperado

- **Input**: [1, 640, 640, 3] - Imagem RGB normalizada [0,1]
- **Output**: [1, N, 16] ou [1, 16, 8400] - Formato YOLO
  - 4 valores para bbox (x, y, w, h)
  - 1 valor para objectness/confidence
  - 11 valores para classes (0-9 dígitos + channel)

## labels.txt (conteúdo)

```
0
1
2
3
4
5
6
7
8
9
channel
```

## Observações

- Os modelos NÃO serão comprimidos no APK (noCompress configurado)
- GPU Delegate será usado automaticamente se disponível
- O app detecta o nível do dispositivo e ajusta a configuração
