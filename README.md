# PowerVision

Waleed Shammarez · University of Toronto · CSC211

Predicting indoor drone steering from one forward-facing camera frame using human judgments, an edge rule, a custom CNN and Qwen3-VL.

- [Final poster](poster.pdf)
- [Supplemental report and prompt log](supplemental.pdf)
- [Evaluation script](eval.py)

Run `python eval.py --diagnostics` from the repository root to reproduce the held-out comparison from the saved predictions. The shared subset contains 50 frames. The full test set contains 1,547 frames.

## Running the methods

Scoring the supplied CSVs requires only Python 3. To generate new predictions, install the Python packages with `python -m pip install numpy pillow torch scikit-learn opencv-python ollama matplotlib`. Obtain the flight images from the [HDIN dataset project](https://github.com/Yingxiu-Chang/HDIN-Dataset) and retain its training, validation and testing folders. Replace `/path/to/HDIN` below with the dataset directory.

```bash
python symbolic.py examples/1651505456471740961.jpg
python powervision_cnn_test.py "/path/to/HDIN" --checkpoint cnn_output_8epochs/cnn_best.pt --ground-truth ground_truth.csv --output cnn_output_8epochs
ollama pull qwen3-vl:8b-instruct
python llm_harness_qwen.py test v3 --root "/path/to/HDIN" --labels ground_truth.csv
```

The final Qwen configuration used prompt v3. The Gemma harness and Qwen v4 are included for the validation comparisons. The supplemental report documents the validation sampling, prompts, training curve, checkpoint selection and GenAI use. The saved test CSVs reproduce the reported scores independently of retraining or running Ollama. The [original epoch-4 checkpoint](cnn_output_8epochs/cnn_best.pt) is included for inference. To retrain separately, run `python powervision_cnn.py "/path/to/HDIN" --epochs 8 --output cnn_retrain`. Download the full image collection from HDIN.


## MarkUs submission

- [Poster](poster.pdf), [supplemental report](supplemental.pdf), and [2:30 presentation script](script.pdf)
- [Held-out test sample](test_sample.jpg): flight steer010, frame 1651505456471740961, recorded Left.
- Run `python symbolic.py`, `python ml_inference.py`, and `python llm_inference.py` without arguments to predict the sample. The last command requires an active Ollama service and `qwen3-vl:8b-instruct`.
- Run `python ml_train.py "/path/to/HDIN" --epochs 8 --output cnn_retrain` to train separately. The run writes `cnn_retrain/training_curve.png` alongside its checkpoint.
- `python eval.py --diagnostics` produces held-out scores, per-flight accuracies, and error counts from the saved CSVs.
