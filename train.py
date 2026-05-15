import os
import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
import time

# إعداد التحويلات للصور
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# تحميل البيانات
train_dataset = datasets.ImageFolder(r'C:\Users\pc\مشروع تنقيب\Myproject\Myproject\part1\train', transform=transform)
test_dataset = datasets.ImageFolder(r'C:\Users\pc\مشروع تنقيب\Myproject\Myproject\part1\test', transform=transform)

# تقسيم بيانات التدريب إلى تدريب والتحقق
train_size = int(0.8 * len(train_dataset))
val_size = len(train_dataset) - train_size
train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

# إعداد المحملات
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# تحميل ResNet50
weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights)

# تعديل الطبقة الأخيرة
num_classes = 2  # عدد التصنيفات (ذكر/أنثى)
model.fc = nn.Linear(model.fc.in_features, num_classes)

# وضع الجهاز (CPU أو GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# دالة الخسارة والمُحسّن
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# مسار حفظ النقاط المرحلية
checkpoint_path = 'checkpoint.pth'

def save_checkpoint(epoch, model, optimizer, loss):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, checkpoint_path)
    print(f'Checkpoint saved at epoch {epoch}')

def load_checkpoint(model, optimizer):
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f'Checkpoint loaded. Resuming from epoch {start_epoch}')
        return start_epoch, checkpoint['loss']
    else:
        print('No checkpoint found. Starting from scratch.')
        return 0, None

# دالة التدريب
def train_model(model, criterion, optimizer, num_epochs=25):
    start_epoch, _ = load_checkpoint(model, optimizer)

    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        print(f'Starting epoch {epoch + 1}/{num_epochs}')

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {epoch_loss:.4f}')

        # حفظ النقطة المرحلية
        save_checkpoint(epoch, model, optimizer, epoch_loss)

        # التحقق من النموذج
        model.eval()
        corrects = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                corrects += torch.sum(preds == labels.data)

        val_acc = corrects.double() / len(val_loader.dataset)
        print(f'Validation Accuracy after epoch {epoch + 1}: {val_acc:.4f}')
        print('-----------------------------------------------------')

# تدريب النموذج
start_time = time.time()
train_model(model, criterion, optimizer, num_epochs=25)
end_time = time.time()

print(f'Training complete in {(end_time - start_time) / 60:.2f} minutes')

# حفظ النموذج النهائي
torch.save(model.state_dict(), 'model.pth')
print('Final model saved as model.pth')

# اختبار النموذج
model.eval()
test_corrects = 0
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        test_corrects += torch.sum(preds == labels.data)

test_acc = test_corrects.double() / len(test_loader.dataset)
print(f'Test Accuracy: {test_acc:.4f}')
