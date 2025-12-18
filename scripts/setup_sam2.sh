#!/bin/bash
# Setup script for SAM2 integration

echo "Setting up SAM2 for ViSTA-SLAM..."
echo ""

# Check if SAM2 is already installed
if python -c "import sam2" 2>/dev/null; then
    echo "SAM2 is already installed."
else
    echo "Installing SAM2..."
    pip install git+https://github.com/facebookresearch/sam2.git
fi

# Create checkpoints directory if it doesn't exist
mkdir -p pretrains

echo ""
echo "SAM2 setup complete!"
echo ""
echo "Next steps:"
echo "1. Download SAM2 checkpoint from: https://github.com/facebookresearch/sam2"
echo "2. Recommended model: sam2.1_hiera_tiny (fastest, 38.9M parameters)"
echo "3. Download link: https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
echo "4. Place the checkpoint file in: pretrains/sam2.1_hiera_tiny.pt"
echo ""
echo "Available models:"
echo "  - sam2.1_hiera_tiny (38.9M, fastest)"
echo "  - sam2.1_hiera_small (46M)"
echo "  - sam2.1_hiera_base_plus (80.8M)"
echo "  - sam2.1_hiera_large (224.4M, most accurate)"
echo ""
echo "To test SAM2 inference:"
echo "  python test_sam2_inference.py --image <path_to_image>"

