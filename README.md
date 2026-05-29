# HINT: Histopathology-based Interpretable Network for Prognostic and Treatment Guidance

**Deep learning on histopathology predicts prognosis and adjuvant treatment benefit in head and neck cancer: a multicenter, model development and validation study**

*npj Digital Medicine* (under review)

---

## Prerequisites

The code was tested with:

- 1 NVIDIA GPU (16 GB VRAM or above recommended)
- Python 3.8+
- PyTorch 1.12+
- OpenSlide

---

## Installation

Clone this repository and create a conda environment:

```bash
git clone https://github.com/yyyhd/HINT.git
cd HINT

conda create -n hint python=3.8 -y
conda activate hint
pip install --upgrade pip
pip install torch torchvision openslide-python h5py pandas numpy scikit-survival lifelines matplotlib
```

---

## Model Weights

Download the pretrained HINT model weights from [Google Drive](https://drive.google.com/drive/folders/193X5MwRg7evIvgRogWCLQwGn5NGryD4H?usp=drive_link), then place them under `./checkpoint/`:

- DFS model: `./checkpoint/dfs/checkpoint.pt`
- OS model: `./checkpoint/os/checkpoint.pt`

---

## Image Processing Pipeline

### Extract Tiles from Whole Slide Images

Preprocess slides following [CLAM](https://github.com/mahmoodlab/CLAM), including tissue segmentation and patch tiling:

```bash
python create_patches_fp.py \
  --source ./slides \
  --save_dir ./patch \
  --patch_size 256 \
  --seg --patch --stitch
```

### Extract Image Feature Embeddings

Download the pretrained [RetCCL](https://github.com/Xiyue-Wang/RetCCL) weights and place them at:

```text
./checkpoints/retccl/best_ckpt.pth
```

Extract 40x patch-level embeddings:

```bash
python extract_features.py \
  --data_h5_dir ./patch \
  --data_slide_dir ./slides \
  --slide_ext .tif \
  --csv_path ./process_list_autogen.csv \
  --feat_dir ./features_directory \
  --batch_size 256 \
  --custom_downsample 0
```

Features are saved under `./features_directory/pt_files_40/`.

Extract 20x patch-level embeddings:

```bash
python extract_features.py \
  --data_h5_dir ./patch \
  --data_slide_dir ./slides \
  --slide_ext .tif \
  --csv_path ./process_list_autogen.csv \
  --feat_dir ./features_directory \
  --batch_size 256 \
  --custom_downsample 1
```

Features are saved under `./features_directory/pt_files_20/`.

---

## Test Example

Use `test_survival_inference.py` to run inference and print risk scores. A single case can be used to verify prediction and obtain a risk score. The script reports the C-index only when enough cases with comparable survival outcomes are available.

Download the test data from [Google Drive](https://drive.google.com/drive/folders/194_rGaLgRnf0CGB9xSa6kVOLK8hWtn2C?usp=drive_link), then place them under `./features_directory/`:


```bash
python test_survival_inference.py \
  --checkpoint_path checkpoint/dfs/checkpoint.pt \
  --features_dir features_directory \
  --csv_path dataset_csv/test_dfs.csv \
  --id_col case_id \
  --label_col survival_months \
  --censorship_col censorship \
  --feature_scales pt_files_40 pt_files_20
```

To test the OS model, replace the checkpoint and CSV paths with `checkpoint/os/checkpoint.pt` and `dataset_csv/test_os.csv`.

The script concatenates all selected scale features for each case, prints the predicted risk score for every evaluated case, and prints the final C-index when enough valid and comparable cases are available.


---

## Contact

Please open a GitHub issue or contact drxchsong@163.com or maoning@pku.edu.cn.

---

## License

HINT is made available under the **CC BY-NC-SA 4.0 License** for non-commercial academic use.

---

## Citation

If you find our work useful in your research, please consider citing our paper:

```bibtex
@article{yu2026hint,
  title={Deep learning on histopathology predicts prognosis and adjuvant treatment benefit
         in head and neck cancer: a multicenter, model development and validation study},
  author={Yu, Pengyi and Zhang, Haicheng and Hou, Runping and Cui, Wei and Chen, Xiumei
          and others},
  journal={npj Digital Medicine},
  year={2026}
}
```
