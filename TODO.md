# Model Size Reduction TODO

- [x] Create quantize.py script to load existing models, apply dynamic quantization, and save quantized versions (gesture_model_quantized.pth and gesture_model_quantized.pkl)
- [x] Update detect.py to load the quantized model instead of the original
- [x] Run the quantization script to generate smaller models
- [x] Test the updated detection script to ensure it works with quantized models
