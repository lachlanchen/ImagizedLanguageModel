# Stored examples for the reading eye (Chinese)

What the eye (`ilm/eye.py`, no trained weight) saw of handwriting and of six historic stages of Chinese writing: for every sign, the mean of its description over the training images of that kind of writing. 27,148 prototypes of 518 numbers at 16 bits. No gradient step was taken to make it; `scripts/build_eye_memory.py` rebuilds it in about five CPU-minutes.

| Kind of writing | training images | signs |
|---|---:|---:|
| Real handwriting | 191,938 | 4,803 |
| Oracle bone | 55,299 | 1,549 |
| Bronze | 32,190 | 2,586 |
| Seal | 9,243 | 9,091 |
| Spring and Autumn | 5,485 | 1,425 |
| Warring States | 54,446 | 4,804 |
| Clerical | 2,903 | 2,890 |

Use:

```
python3 -m ilm.reader read --model models/reader_zh --memory models/eye_memory_zh --image page.png
```

Measured on images kept out of these means ([E39](../../references/reading_eye_result.md), [E40](../../references/eye_pose_result.md)): 80% of handwritten characters and 58% of oracle-bone characters named by the eye alone; more with context.

**Sources and licence.** Derived from the Traditional Chinese Handwriting Dataset (AI.FREE Team, from STUST EECS Chinese MNIST; https://github.com/AI-FREE-Team/Traditional-Chinese-Handwriting-Dataset) and from EVOBC. Both are CC BY-NC-SA 4.0, and so is this file: attribution, non-commercial use, share alike. The split is that of experiment E33, so the test images of E33, E39 and E40 are not in these means.
