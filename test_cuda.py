import torch

print("Версия PyTorch:", torch.__version__)
print("Доступна ли CUDA (видеокарта):", torch.cuda.is_available())

if torch.cuda.is_available():
    print("Название видеокарты:", torch.cuda.get_device_name(0))
else:
    print("ВНИМАНИЕ: PyTorch не видит GPU. Нужно переустановить PyTorch с поддержкой CUDA.")