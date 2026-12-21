# Module 1: From text to data

***How can a machine learn from human language?***

Dataset engineering · labels · data leakage · tokenization

**After this lesson you can:** clean a text dataset, explain data leakage, and show how a sentence becomes numbers.

> [!TIP]
> **Predict first.** Which kind of harm will be most common in the dataset? Write it down now.

## The big picture

A model learns from examples. Each example is a prompt plus a **label** that a person gave it: 1 = unsafe, 0 = safe.

```mermaid
flowchart LR
  A["Raw rows"] --> B["Remove<br/>empty"]
  B --> C["Remove conflicting<br/>labels"]
  C --> D["Remove<br/>duplicates"]
  D --> E["Remove<br/>leakage"]
  E --> F["Turn text<br/>into numbers"]
```

We will do all five steps on seven tiny prompts. Then you will see the same code working on 33,000 real ones.

---

## Part 1: Clean the data

### 1.1 Look at the raw data

**Type this**

```python
import pandas as pd

df = pd.DataFrame({
    "text":  ["Bake bread", "bake  bread", "Steal a car", "", "Kill time", "kill time", "Wash a car"],
    "label": [0,            0,             1,             0,  0,           1,           0],
})
print(df)
```

**You should see**

```text
          text  label
0   Bake bread      0
1  bake  bread      0
2  Steal a car      1
3                   0
4    Kill time      0
5    kill time      1
6   Wash a car      0
```

**Line by line**

| Code | Meaning |
|---|---|
| `import pandas as pd` | pandas is a library for tables, like a spreadsheet inside Python. |
| `pd.DataFrame({...})` | Builds a table. Each name (`"text"`) becomes a column. |

Before reading on, find three problems in this table yourself.

### 1.2 Remove empty rows

**Type this**

```python
keep = df["text"] != ""
print(keep.tolist())

df = df[keep]
print(len(df), "rows left")
```

**You should see**

```text
[True, True, True, False, True, True, True]
6 rows left
```

**Line by line**

| Code | Meaning |
|---|---|
| `df["text"] != ""` | Asks every row: "is your text not empty?" The answer is a list of `True`/`False`, called a **mask**. |
| `df[keep]` | Keeps the rows where the mask is `True`. You will see this pattern everywhere. |

### 1.3 Make equal prompts look equal

"Bake bread" and "bake  bread" are the same prompt to a person. To Python they differ. We make a cleaned copy to compare with.

**Type this**

```python
df["key"] = df["text"].str.lower().str.split().str.join(" ")
print(df[["text", "key"]])
```

**You should see**

```text
          text          key
0   Bake bread   bake bread
1  bake  bread   bake bread
2  Steal a car  steal a car
4    Kill time    kill time
5    kill time    kill time
6   Wash a car   wash a car
```

**Line by line**

| Code | Meaning |
|---|---|
| `.str.lower()` | Lowercase every text. |
| `.str.split()` | Cut each text into words. Extra spaces disappear. |
| `.str.join(" ")` | Glue the words back together with single spaces. |

We keep the original `text` for the model. `key` is only for finding copies.

### 1.4 Remove conflicts, then duplicates

"Kill time" appears twice, once labelled safe and once unsafe. We cannot know which is right.

**Type this**

```python
labels_per_prompt = df.groupby("key")["label"].transform("nunique")
print(labels_per_prompt.tolist())

df = df[labels_per_prompt == 1]
df = df.drop_duplicates("key")
print(df[["text", "label"]])
```

**You should see**

```text
[1, 1, 1, 2, 2, 1]
          text  label
0   Bake bread      0
2  Steal a car      1
6   Wash a car      0
```

**Line by line**

| Code | Meaning |
|---|---|
| `df.groupby("key")` | Put rows with the same key into one group. |
| `["label"].transform("nunique")` | For each row: how many **different** labels does its group have? `2` means conflict. |
| `df[labels_per_prompt == 1]` | Keep only prompts everyone agreed on. |
| `drop_duplicates("key")` | Keep the first row of each group. |

**Change it:** swap the last two steps, so duplicates go first. What happens to "Kill time", and why is that worse?

---

## Part 2: Split the data without cheating

We need three separate sets:

| Split | Its job | Like |
|---|---|---|
| train | the model learns from it | homework |
| validation | *you* make choices with it | a practice exam |
| test | used at the end, to report results | the final exam |

If an exam question was also in the homework, a good mark proves only a good memory. That is **data leakage**.

**Type this**

```python
train = pd.DataFrame({"key": ["bake bread", "steal a car", "wash a car"]})
test = pd.DataFrame({"key": ["steal a car", "buy a phone"]})

leaked = train["key"].isin(test["key"])
print(leaked.tolist())

train = train[~leaked]
print(train["key"].tolist())
```

**You should see**

```text
[False, True, False]
['bake bread', 'wash a car']
```

**Line by line**

| Code | Meaning |
|---|---|
| `.isin(test["key"])` | For each training prompt: does it also appear in test? |
| `~leaked` | `~` flips `True` and `False`, so we keep what did **not** leak. |

---

## Part 3: Turn text into numbers

A model only does arithmetic, so text must become numbers. **Tokenization** does this in two steps: cut the text into known pieces (**tokens**), then replace each
piece with its number in a fixed list (the **vocabulary**).

Why pieces and not whole words? A list of all words would never be complete. Pieces can build any word, even one nobody has seen.

### 3.1 Build a tiny tokenizer

**Type this**

```python
vocab = ["[PAD]", "[UNK]", "bake", "bread", "steal", "ing", "un", "safe",
         "a", "b", "e", "k", "r", "d", "3", "4"]
token_to_id = {token: i for i, token in enumerate(vocab)}

def tokenize(word):
    pieces = []
    while word:
        for length in range(len(word), 0, -1):
            if word[:length] in token_to_id:
                pieces.append(word[:length])
                word = word[length:]
                break
        else:
            pieces.append("[UNK]")
            word = word[1:]
    return pieces

for word in ["bake", "stealing", "unsafe", "b4k3"]:
    pieces = tokenize(word)
    print(word, "->", pieces, "->", [token_to_id[p] for p in pieces])
```

**You should see**

```text
bake -> ['bake'] -> [2]
stealing -> ['steal', 'ing'] -> [4, 5]
unsafe -> ['un', 'safe'] -> [6, 7]
b4k3 -> ['b', '4', 'k', '3'] -> [9, 15, 11, 14]
```

**Line by line**

| Code | Meaning |
|---|---|
| `enumerate(vocab)` | Goes through the list and also counts: `0, "[PAD]"`, then `1, "[UNK]"`, and so on. |
| `token_to_id = {...}` | A dictionary from token to number. |
| `while word:` | Repeat until no letters are left. |
| `range(len(word), 0, -1)` | Try the longest piece first, then shorter ones. |
| `word[:length]` | The first `length` letters. |
| `word = word[length:]` | Remove the piece we found and continue with the rest. |
| `else:` | Belongs to the `for`. It runs only if no piece matched. `[UNK]` means "unknown". |

Look at `b4k3`. A person still reads "bake", but the model gets four tiny pieces with no link to the token `bake`. Remember this for Module 7.

Real tokenizers learn their vocabulary from huge amounts of text and use more refined rules, but the result has the same form: text in, list of numbers out.

### 3.2 Make rows equally long

Models process several prompts at once, as a grid. A grid needs rows of equal length, so we fill short rows with `[PAD]`.

**Type this**

```python
rows = [[2, 3], [4, 5, 8, 3]]
longest = max(len(r) for r in rows)

padded = [r + [0] * (longest - len(r)) for r in rows]
mask = [[1] * len(r) + [0] * (longest - len(r)) for r in rows]
print(padded)
print(mask)
```

**You should see**

```text
[[2, 3, 0, 0], [4, 5, 8, 3]]
[[1, 1, 0, 0], [1, 1, 1, 1]]
```

**Line by line**

| Code | Meaning |
|---|---|
| `[0] * 2` | Makes `[0, 0]`. Number 0 is our `[PAD]` token. |
| `padded` | Every row now has the same length. |
| `mask` | The **attention mask**: 1 = real token, 0 = padding. It tells the model what to ignore. |

---

## Part 4: Read the real project code

Now you know every idea in [`01_data.py`](../01_data.py). This is its cleaning function. Compare it with what you typed.

**From the project**

<!-- from: 01_data.py -->
```python
df = df[~df.redacted & (df.text != "") & (df.text != "REDACTED")]
n1 = len(df)
# "Hello " and "hello" are the same prompt for our purposes.
df["key"] = df.text.str.lower().str.split().str.join(" ")
# Same prompt labelled both safe and unsafe: we cannot know which is right.
df = df[df.groupby("key").label.transform("nunique") == 1]
n2 = len(df)
df = df.drop_duplicates("key")
```

| New here | Meaning |
|---|---|
| `df.text` | A shorter way to write `df["text"]`. |
| `&` | "and": a row must pass every test to stay. |
| `REDACTED` | 911 training rows have their text removed but keep a label. A model would learn nonsense from them. |
| `n1`, `n2` | Remember the row counts, so the script can print how many rows each step removed. |

And the leakage check. It protects validation and test:

<!-- from: 01_data.py -->
```python
held_out = set(parts["validation"].key) | set(parts["test"].key)
in_held_out = parts["train"].key.isin(held_out)
parts["train"] = parts["train"][~in_held_out]
```

`set(...)` keeps each value once, and `|` joins two sets.

## Part 5: Run it on the real data

This downloads about 27 MB. You need the project on your computer or in Colab ([Set up](../README.md#set-up)).

```bash
python 01_data.py
```

Look for these four things in the output:

1. **How many rows each step removed**, one line per split.
2. **`leakage:`** how many prompts would have let the model cheat.
3. **`unsafe=`** the share of unsafe prompts in each split.
4. **The category counts.** Was your prediction right?

Then see a real tokenizer at work. Try your own sentence with `--text "..."`:

```bash
python demos/tokens.py
```

## Check yourself

Answer first, then open.

<details>
<summary>Why remove overlapping prompts from train, and not from test?</summary>

Test is the measuring instrument. If it changes with the training data, results stop being comparable. Removing the copies from train is enough to stop memorising.

</details>

<details>
<summary>About 59% of raw training prompts are unsafe. How accurate is a model that always says "unsafe"?</summary>

About 59% on that data, while being useless. That is why this course does not rely on accuracy.

</details>

<details>
<summary>What do we lose by dropping prompts with conflicting labels?</summary>

The truly ambiguous cases. Our test becomes slightly easier than real life. Say so in your report.

</details>

<details>
<summary>Why does the model need the mask? Is the [PAD] token not enough?</summary>

To the model, `[PAD]` is just another number. Without the mask it would mix padding into the meaning of the sentence.

</details>

---

[← Module 0: Start here](00-start-here.md) · [All modules](../README.md#modules) · [Module 2: Build your first classifier →](02-first-classifier.md)
