# SMS model evaluation

The fixed evaluation files are:

- `dataset/India_SMS_eval_holdout.csv`: a 20% holdout from the labeled India SMS corpus, split by message-template groups. The current holdout has 425 messages: 265 ham and 160 spam.
- `dataset/Indian_SMS_language_eval.csv`: a separate 14-message Hindi/Hinglish starter set. It is curated and too small to support a real-world language-accuracy claim.

Do not copy either holdout into training data or manual training feedback. `train_svm_sms_model.py` excludes both sets by template from its core, reviewed, curated, and supplemental training inputs. It writes a metadata stamp beside the model so evaluation refuses to compare a model trained before the holdout was reserved.

## Run

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe build_sms_evaluation_sets.py
.\.venv\Scripts\python.exe train_svm_sms_model.py
.\.venv\Scripts\python.exe evaluate_sms_model.py
```

`evaluate_sms_model.py` reports accuracy, precision/recall, confusion matrix, and the false-positive rate on genuine messages. Its prediction export contains opaque case IDs and model scores, not message text. Model scores are not calibrated real-world fraud probabilities.

The main holdout is built from an existing public-style corpus, so it is a repeatable baseline, not a replacement for a larger, freshly collected and independently labeled Indian SMS benchmark. The small Hindi/Hinglish set is only a starter quality check.
