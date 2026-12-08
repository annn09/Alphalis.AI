import os
import io
import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import LabelEncoder

# Maps your exact subfolder names to readable vocalization labels
FOLDER_LABEL_MAP = {
    "roar_audiofiles": "Social Reunion Chorus Roar",
    "rumbles_audiofiles": "Matriarch Herd Contact Rumble",
    "trumpet_audiofiles": "Predator & Threat Trumpet Alert",
    "calf_audiofiles": "Calf Nursing & Attention Call",
    "musth_bull_audiofiles": "Musth Bull Power Rumble",
    "foraging_audiofiles": "Foraging & Resource Location Call",
}


class InfrasoundAudioProcessor:
    def __init__(self, sample_rate=2000, duration=6, fmin=0.0, fmax=250.0, n_mels=128, n_fft=1024, hop_length=256):
        self.sample_rate = sample_rate
        self.duration = duration
        self.fmin = fmin
        self.fmax = fmax
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.target_length = sample_rate * duration

    def load_and_preprocess(self, audio_bytes):
        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=self.sample_rate, duration=self.duration, mono=True)
        if len(y) < self.target_length:
            y = np.pad(y, (0, self.target_length - len(y)), mode='constant')
        else:
            y = y[:self.target_length]
        return y, sr

    def extract_infrasound_spectrogram(self, y):
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=self.sample_rate, n_fft=self.n_fft,
            hop_length=self.hop_length, n_mels=self.n_mels,
            fmin=self.fmin, fmax=self.fmax
        )
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        return (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)


class ElephantAudioDataset(Dataset):
    def __init__(self, root_dir):
        self.processor = InfrasoundAudioProcessor()
        self.file_paths = []
        self.raw_labels = []

        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"Could not find data folder at: {root_dir}")

        for folder_name in sorted(os.listdir(root_dir)):
            class_folder = os.path.join(root_dir, folder_name)
            if os.path.isdir(class_folder):
                readable_label = FOLDER_LABEL_MAP.get(folder_name, folder_name)
                for fname in os.listdir(class_folder):
                    if fname.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
                        self.file_paths.append(os.path.join(class_folder, fname))
                        self.raw_labels.append(readable_label)

        if not self.file_paths:
            raise ValueError(
                f"No audio files found inside '{root_dir}'. "
                "Add .wav or .mp3 files into roar_audiofiles, rumbles_audiofiles, or trumpet_audiofiles."
            )

        self.encoder = LabelEncoder()
        self.encoded_labels = self.encoder.fit_transform(self.raw_labels)
        self.classes = list(self.encoder.classes_)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        with open(self.file_paths[idx], "rb") as f:
            audio_bytes = f.read()

        y, _ = self.processor.load_and_preprocess(audio_bytes)
        spec = self.processor.extract_infrasound_spectrogram(y)

        spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze(0)
        label_tensor = torch.tensor(self.encoded_labels[idx], dtype=torch.long)
        return spec_tensor, label_tensor


class BioacousticInfrasoundCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def train_elephant_model(data_dir, save_path, epochs=25):
    dataset = ElephantAudioDataset(data_dir)
    val_size = max(1, int(0.2 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=min(8, train_size), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(8, val_size), shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = BioacousticInfrasoundCNN(num_classes=len(dataset.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for specs, labels in train_loader:
            specs, labels = specs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(specs), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for specs, labels in val_loader:
                specs, labels = specs.to(device), labels.to(device)
                preds = model(specs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = 100 * correct / max(1, total)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {train_loss/len(train_loader):.4f} | Val Acc: {val_acc:.1f}%")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": dataset.classes
    }, save_path)
    print(f"\nTraining complete! Saved trained model to: {save_path}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_folder = os.path.join(base_dir, "data", "elephant_audio")
    model_output = os.path.join(base_dir, "models", "elephant_cnn.pth")
    train_elephant_model(data_dir=data_folder, save_path=model_output, epochs=25)
