"""Copia literal de duas arquiteturas do SenseFi para o Widar.

Origem: sensefi/widar_model.py (repositorio xyanchen/WiFi-CSI-Sensing-Benchmark),
classes Widar_LeNet e Widar_CNN_GRU. Ver a licenca em sensefi/LICENSE.

Por que copiar em vez de importar: o widar_model.py importa torchvision e einops
no topo do arquivo (usados por outros modelos, como ResNet e ViT). Copiar so
estas duas classes evita instalar essas dependencias.

Nada foi alterado no corpo das classes. Observacao: a Widar_CNN_GRU original
termina com nn.Softmax, e o treino usa CrossEntropyLoss (que ja aplica softmax
internamente). Mantivemos assim de proposito, para testar o modelo como ele e.
"""
import torch.nn as nn


class Widar_LeNet(nn.Module):
    def __init__(self, num_classes):
        super(Widar_LeNet,self).__init__()
        self.encoder = nn.Sequential(
            #input size: (22,20,20)
            nn.Conv2d(22,32,6,stride=2),
            nn.ReLU(True),
            nn.Conv2d(32,64,3,stride=1),
            nn.ReLU(True),
            nn.Conv2d(64,96,3,stride=1),
            nn.ReLU(True),
        )
        self.fc = nn.Sequential(
            nn.Linear(96*4*4,128),
            nn.ReLU(),
            nn.Linear(128,num_classes)
        )
    def forward(self,x):
        x = self.encoder(x)
        x = x.view(-1,96*4*4)
        out = self.fc(x)
        return out


class Widar_CNN_GRU(nn.Module):
    def __init__(self,num_classes):
        super(Widar_CNN_GRU,self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1,8,6,2),
            nn.ReLU(),
            nn.Conv2d(8,16,3,1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(16*3*3,64),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(64,64),
            nn.ReLU(),
        )
        self.gru = nn.GRU(64,128,num_layers=1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128,num_classes),
            nn.Softmax(dim=1)
        )
    def forward(self,x):
        batch_size = len(x)
        # batch x 22 x 20 x 20
        x = x.view(batch_size*22,1,20,20)
        # 22*batch x 1 x 20 x 20
        x = self.encoder(x)
        # 22*batch x 16 x 3 x 3
        x = x.view(-1,16*3*3)
        x = self.fc(x)
        # 22*batch x 64
        x = x.view(-1,22,64)
        x = x.permute(1,0,2)
        # 22 x batch x 64
        _, ht = self.gru(x)
        outputs = self.classifier(ht[-1])
        return outputs