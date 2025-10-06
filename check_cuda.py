import torch
import sys
print('python', sys.version)
print('torch', torch.__version__)
print('torch.version.cuda', torch.version.cuda)
print('cuda_available', torch.cuda.is_available())
print('cuda_count', torch.cuda.device_count())
print('cudnn_enabled', torch.backends.cudnn.enabled)
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        try:
            print(f'device_{i}_name', torch.cuda.get_device_name(i))
        except Exception as e:
            print('device_name_error', e)
