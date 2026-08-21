import torch
import torch.nn as nn
import torch.nn.functional as F  # needed for CBAM3D adaptive pooling operations


class BasicBlock3D(nn.Module): # BasicBlock3D contains the architecture of a single block
# one single block: conv3D -> BatchNorm -> ReLU -> conv3D -> BatchNorm -> skip connection -> ReLU
    """
    3D Basic Residual Block used in ResNet-34.
    Two 3x3x3 conv layers with a skip connection.
    Expansion = 1 (output channels == input channels for BasicBlock)
    """
    expansion = 1 # class-level variable confirming that input and output channels are equal within each block (no expansion)
    # This distinguises BasicBlock from BottleNeckBlock used in deeper ResNets like ResNet-50 where expansion = 4

    # init of BasicBlock3D
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        """
        Args:
            in_channels:  Number of input feature maps
            out_channels: Number of output feature maps
            stride:       Stride for first conv (used to downsample spatial dims)
            downsample:   Optional 1x1x1 conv to match dimensions in skip connection
        """
        super(BasicBlock3D, self).__init__()

        # First conv layer: may downsample spatially via stride
        self.conv1 = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False # standard when BatchNorm follows, BatchNorm already handles the bias term
        )
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # Second conv layer: always stride=1, preserves spatial dims
        self.conv2 = nn.Conv3d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm3d(out_channels)

        # Downsample skip connection if spatial dims or channels change
        self.downsample = downsample

    # forward pass of one BasicBlock, how data flows through it during training
    def forward(self, x):
        identity = x  # save input for skip connection

        out = self.conv1(x) # transform
        out = self.bn1(out) # normalize
        out = self.relu(out) # activate

        out = self.conv2(out) # transform again
        out = self.bn2(out) # normalize (no ReLU yet)

        # If dimensions changed, adjust skip connection
        if self.downsample is not None:
            identity = self.downsample(x)

        # The core of ResNet. Adds the original input back to the transformed output.
        # This is what makes it residual. The block learns the difference (residual) from the input rather than a completely new representation
        out += identity  # skip connection: add input to output
        out = self.relu(out) # ReLU is applied after the addition, not before

        return out

# separate classes with BasicBlock3D because they serve different purpose.
# BasicBlock3D defines one reusable unit, ResNet3D assembles multiple copies into the full network via _make_layer
# Clean design in case we want to swap to a different block type

class CBAM3D(nn.Module):
    """
    3D Convolutional Block Attention Module (CBAM).
    Applies channel attention followed by spatial attention sequentially.
    
    Designed for 3D medical imaging feature maps.
    Inserted after layer2 (128ch, 8x8x8) and layer3 (256ch, 4x4x4) in ResNet3D.
    
    Reference: Woo et al. "CBAM: Convolutional Block Attention Module" ECCV 2018
    
    Args:
        channels:        Number of input/output channels
        reduction_ratio: Bottleneck reduction ratio for channel attention MLP
                        ratio=16 is standard CBAM setting — balances
                        expressiveness and overfitting risk for small datasets
    """
    def __init__(self, channels, reduction_ratio=16):
        super(CBAM3D, self).__init__()

        self.channels        = channels
        self.reduction_ratio = reduction_ratio

        # Channel Attention
        # Shared MLP — same weights used for both avg and max pooled features
        # Bottleneck: channels → channels//reduction_ratio → channels
        self.channel_mlp = nn.Sequential(
            # Flatten to 1D for MLP — feature map already pooled to (C, 1, 1, 1)
            nn.Flatten(),                                              # (batch, C)
            nn.Linear(channels, channels // reduction_ratio, bias=False),  # compress
            nn.ReLU(inplace=False),                                    # inplace=False — avoids gradient hook conflicts
            nn.Linear(channels // reduction_ratio, channels, bias=False),  # expand back
        )

        # Spatial Attention
        # 3D conv on concatenated avg+max pooled channel maps
        # Input: 2 channels (avg pool + max pool concatenated)
        # Output: 1 channel spatial attention map
        self.spatial_conv = nn.Conv3d(
            in_channels=2,           # avg pooled + max pooled concatenated
            out_channels=1,          # single spatial attention map
            kernel_size=7,           # large kernel — captures broad spatial context
            padding=3,               # same padding — preserves spatial dimensions
            bias=False
        )

    def forward(self, x):
        """
        Apply channel then spatial attention to input feature map.
        
        Args:
            x: Feature map tensor (batch, C, D, H, W)
        
        Returns:
            Attended feature map — same shape as input (batch, C, D, H, W)
        """

        # Channel Attention
        # Step 1: Global average pool across spatial dims → (batch, C, 1, 1, 1)
        avg_pool = F.adaptive_avg_pool3d(x, (1, 1, 1))  # summarizes overall activation
        # Step 2: Global max pool across spatial dims → (batch, C, 1, 1, 1)
        max_pool = F.adaptive_max_pool3d(x, (1, 1, 1))  # captures peak activation

        # Step 3: Pass both through shared MLP
        # Flatten removes spatial dims (1,1,1) — MLP expects (batch, C)
        avg_out = self.channel_mlp(avg_pool)  # (batch, C)
        max_out = self.channel_mlp(max_pool)  # (batch, C)

        # Step 4: Add outputs and apply sigmoid → channel weights (batch, C)
        # Sigmoid squashes to 0-1 — each channel gets an importance score
        channel_weights = torch.sigmoid(avg_out + max_out)  # (batch, C)

        # Step 5: Reshape for broadcasting → (batch, C, 1, 1, 1)
        channel_weights = channel_weights.view(x.size(0), x.size(1), 1, 1, 1)

        # Step 6: Apply channel weights to input — amplify important channels
        x_channel = x * channel_weights  # (batch, C, D, H, W)

        # Spatial Attention
        # Step 7: Average pool across channel dim → (batch, 1, D, H, W)
        avg_spatial = torch.mean(x_channel, dim=1, keepdim=True)  # mean across channels
        # Step 8: Max pool across channel dim → (batch, 1, D, H, W)
        max_spatial, _ = torch.max(x_channel, dim=1, keepdim=True)  # max across channels

        # Step 9: Concatenate along channel dim → (batch, 2, D, H, W)
        spatial_cat = torch.cat([avg_spatial, max_spatial], dim=1)

        # Step 10: Conv3d + sigmoid → spatial attention map (batch, 1, D, H, W)
        spatial_weights = torch.sigmoid(self.spatial_conv(spatial_cat))

        # Step 11: Apply spatial weights — amplify important spatial regions
        x_out = x_channel * spatial_weights  # (batch, C, D, H, W)

        return x_out


class ResNet3D(nn.Module):
    """
    Full 3D ResNet-34 for binary brain tumor classification.
    Optionally fuses clinical data (age + sex) via late fusion.

    Architecture:
        conv1 → bn → relu → maxpool
        layer1: 3 BasicBlocks, 64 channels
        layer2: 4 BasicBlocks, 128 channels
        layer3: 6 BasicBlocks, 256 channels
        layer4: 3 BasicBlocks, 512 channels
        avgpool → flatten → (optional fusion) → fc → logits

    Output: logits (batch, num_classes) — no softmax applied here.
    """

    # this init builds the complete architecture of ResNet3D
    def __init__(self, num_classes=2, use_clinical=False, in_channels=1):
        """
        Args:
            num_classes:  Number of output classes (2: glioma vs meningioma)
            use_clinical: Whether to fuse age + sex features (late fusion)
        """
        super(ResNet3D, self).__init__()

        self.use_clinical = use_clinical
        self.in_channels = 64  # tracks current channel count as we build layers

    
        # Input: (batch, C, 128, 128, 128) — C channels (1 for single modality, 4 for multimodal)
        # Output: (batch, 64, 32, 32, 32)
        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)  # Input channels driven by config — 1 for single modality, 4 for multimodal
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        # After maxpool: (batch, 64, 16, 16, 16)

    
        self.layer1 = self._make_layer(64,  blocks=3, stride=1)
        self.layer2 = self._make_layer(128, blocks=4, stride=2)
        self.cbam2  = CBAM3D(128, reduction_ratio=16)  # attention after layer2 — (batch, 128, 8, 8, 8)
        self.layer3 = self._make_layer(256, blocks=6, stride=2)
        self.cbam3  = CBAM3D(256, reduction_ratio=16)  # attention after layer3 — (batch, 256, 4, 4, 4)
        self.layer4 = self._make_layer(512, blocks=3, stride=2)

    
        # Collapses spatial dims to 1x1x1 regardless of input size
        # Output: (batch, 512, 1, 1, 1) → flattened to (batch, 512)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))

    
        cnn_features = 512  # ResNet-34 always outputs 512 features

        if use_clinical:
            # Late fusion: CNN features (512) + age + sex (2) = 514
            clinical_dim = 2
            fusion_input = cnn_features + clinical_dim  # 514

            # Fusion layer: reduce 514 → 256 before final classification
            # This gives the model a chance to learn interactions
            # between imaging and clinical features
            self.fusion_layer = nn.Sequential(
                nn.Linear(fusion_input, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.5) # randomly drops 50% of neurons during training to prevent overfitting
                # treated as a hyperparameter to tune. 0.5 is reasonable for our small dataset
                # need to monitor train and val accuracy
            )
            self.fc = nn.Linear(256, num_classes)
        else:
            # MRI only: 512 → num_classes directly
            self.fusion_layer = None
            self.dropout = nn.Dropout(p=0.5)
            self.fc = nn.Linear(cnn_features, num_classes)

    
        self._initialize_weights() # it is called to initialize all weights properly before training starts

    # this method builds one complete residual stage by stacking multiple BasicBlock3D units
    def _make_layer(self, out_channels, blocks, stride):
        """
        Build one residual layer consisting of `blocks` BasicBlock3D units.

        Args:
            out_channels: Number of output channels for this layer
            blocks:       Number of BasicBlock3D units to stack
            stride:       Stride for the FIRST block (downsamples spatial dims)
                          All subsequent blocks use stride=1
        """
        downsample = None # starts with no skip adjustment needed

        # downsample check
        # If spatial dims change (stride>1) or channels change,
        # we need a 1x1x1 conv on the skip connection to match dimensions
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_channels, out_channels,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )

        layers = []
        # First block handles the stride and channel change
        layers.append(BasicBlock3D(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels  # update for subsequent blocks

        # Remaining blocks: stride=1, channels unchanged
        for _ in range(1, blocks):
            layers.append(BasicBlock3D(out_channels, out_channels))

        return nn.Sequential(*layers) # wraps all blocks into one sequential module.
        # The * unpacks the list into individual arguments.

    # weight initialization BEFORE training starts
    def _initialize_weights(self):
        """
        Kaiming (He) initialization for conv layers.
        Standard practice for ResNet architectures.
        """
        for m in self.modules(): # iterates through every layer in the entire network automatically
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1) # learnable scale = 1
                nn.init.constant_(m.bias, 0) # shift is 0
                # initializing them to 0 and 1 means that at the beginning the model doesnt shift or scale anything.
                # this is a neutral starting point.
                # with 34 layers, bad initialization could make training very slow or unstable.
                # Kaiming initialization is standard for ResNet and one of the reasons it is so reliable for training.
                # !!! IMPORTANT !!! If we load pretrained weights this initialization gets overwritten.
                # Kaiming works as a safety net if some parts of the pretrained loading of weights fails.

    # forward pass of the data, which flows through the network in the exact order.
    def forward(self, x, clinical_data=None):
        """
        Forward pass through the network.

        Args:
            # x:             MRI volume tensor (batch, C, 128, 128, 128)
            clinical_data: Clinical features tensor (batch, 2) — age + sex
                           Only used when use_clinical=True

        Returns:
            logits (batch, num_classes) — raw scores, no softmax
        """
    
        x = self.conv1(x)    # (batch, 64, 64, 64, 64)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # (batch, 64, 16, 16, 16)

        x = self.layer1(x)           # (batch,  64, 16, 16, 16)
        x = self.layer2(x)           # (batch, 128,  8,  8,  8)
        x = self.cbam2(x)            # channel + spatial attention — same shape (batch, 128, 8, 8, 8)
        x = self.layer3(x)           # (batch, 256,  4,  4,  4)
        x = self.cbam3(x)            # channel + spatial attention — same shape (batch, 256, 4, 4, 4)
        x = self.layer4(x)           # (batch, 512,  2,  2,  2)

    
        x = self.avgpool(x)       # (batch, 512, 1, 1, 1)
        x = torch.flatten(x, 1)  # (batch, 512)

    
        if self.use_clinical and clinical_data is not None:
            x = torch.cat([x, clinical_data], dim=1)  # (batch, 514)
            x = self.fusion_layer(x)                  # (batch, 256)

    
        if not self.use_clinical:
            x = self.dropout(x)
        x = self.fc(x)  # (batch, num_classes)

        return x

    def extract_features(self, x):
        """
        Extract 512-dim CNN features before classification.
        Used for xAI analysis (Grad-CAM, t-SNE etc.)

        Args:
            x: MRI volume tensor (batch, 1, 128, 128, 128)

        Returns:
            Feature vector (batch, 512)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)  # (batch, 512)

        return x

# factory function that creates and returns a fully configured model
def get_model(config):
    """
    Create and return a configured ResNet3D model.
    Reads all settings from config dictionary (loaded from config.yaml).

    Args:
        config: Full configuration dictionary

    Returns:
        Configured ResNet3D model instance
    """
    num_classes    = config['data']['num_classes']
    use_clinical   = config['clinical_data']['use_clinical']
    pretrained     = config['model']['pretrained']
    pretrained_path = config['model']['pretrained_path']

    # Create model
    num_modalities = len(config['data']['modalities'])

    model = ResNet3D(
        num_classes=num_classes,
        use_clinical=use_clinical,
        in_channels=num_modalities
    )

    # Load pretrained weights if path is provided
    if pretrained and pretrained_path:
        print(f"Loading pretrained weights from {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location='cpu') # loads the weights to CPU first regardless of were they are saved to avoid device mismatch errors.

        # MedicalNet checkpoints are typically stored under 'state_dict' key
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        # Strip 'module.' prefix from MedicalNet weights
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

        # Handle input channel mismatch for multimodal
        # MedicalNet was trained with 1 channel — average its conv1 weights across new channels
        if num_modalities > 1:
            conv1_weight = state_dict.get('conv1.weight')  # shape [64, 1, 7, 7, 7]
            if conv1_weight is not None:
                # repeat across channel dim then divide — spreads pretrained knowledge equally
                state_dict['conv1.weight'] = conv1_weight.repeat(1, num_modalities, 1, 1, 1) / num_modalities
                print(f"conv1 weights averaged across {num_modalities} input channels")

        # strict=False: skip layers that don't match (e.g. final FC layer)
        # missing are layers in the model not found in the checkpoint (will train from scratch)
        # unexpected are layers in the checkpoint not in the model (ignored)
        missing, unexpected = model.load_state_dict(state_dict, strict=False) # strict = False means mismatched layers are skipped rather than crashing
        print(f"Pretrained weights loaded.")
        print(f"  Missing layers (will train from scratch): {len(missing)}")
        print(f"  Unexpected layers (ignored): {len(unexpected)}")

    elif pretrained and not pretrained_path:
        # Config says pretrained=true but no path provided
        print("Warning: pretrained=true but no pretrained_path set in config.")
        print("Training from scratch with random initialization.")

    # Print model summary
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: ResNet-34 3D — {'with' if use_clinical else 'without'} clinical fusion")
    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    # For full ResNet-34 we should expect ~21M trainable and total params after loading pretrained weights
    # slightly above 21M with clinical
    # severe difference - too low (200,000) or too high (100M) means we should not proceed.

    # response = input("\nModel looks correct? Continue? (Y/N): ")
    # if response.strip().upper() != 'Y':
        # raise SystemExit("Training stopped by user.")

    return model