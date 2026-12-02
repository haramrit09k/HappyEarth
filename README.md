# HappyEarth

**Don't Trash Me**: snap or upload a photo of something you're about to throw away, and the app tells you how to reuse, recycle or compost it, following India's waste segregation rules.

Live app: https://dont-trash-me.herokuapp.com/ (on Heroku's Eco plan, so the first visit after a quiet spell can take 20–30 seconds to wake up)

## Features
- **Upload or take a photo.** Use the "Take a photo" tab to snap the item straight from your phone camera.
- **Top 3 guesses with confidence.** When the model is at least 70% sure, it shows its answer and you can still correct it. When it is less sure, you pick from its top 3 guesses instead of hitting a dead end.
- **A result card for each item**, showing:
  - what to do: *Recycle*, *Compost*, *Reuse*, *Wet waste* or *Special*;
  - which bin it goes in: wet (green) or dry (blue), as required by India's [Solid Waste Management Rules, 2016](https://leap.unep.org/en/countries/in/national-legislation/solid-waste-management-rules-2016);
  - step-by-step disposal advice for India, such as selling to a kabadiwala, keeping wet and dry waste apart, and the [2022 single-use plastic ban](https://pib.gov.in/PressReleasePage.aspx?PRID=1745433);
  - ideas for reusing it;
  - its carbon footprint, with a link to the source. Where no reliable figure exists, the card says so instead of guessing.
- **Recognises 20 everyday items:** beer bottle, book, can, cardboard, egg, flower, food peels, fruit, jute, leaf, meat, newspaper, paper plate, pizza box, plant, plastic bag, plastic bottle, spoilt food, steel container and thermocol.

## Running it locally
Requires Python 3.13.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` installs CPU-only PyTorch from PyTorch's own package index, which keeps the install small enough for Heroku.

## Updating the item information
Everything shown on a result card lives in [`items.json`](items.json), so you can change advice or add sources without touching Python:

- `items`: one entry per class the model predicts, with these fields:
  - `name`: display name;
  - `action`: one of `Recycle`, `Compost`, `Reuse`, `Wet waste`, `Special`;
  - `bin`: `wet` or `dry`;
  - `steps`: disposal steps;
  - `reuse`: reuse ideas;
  - `footprint`: the carbon text, plus the key of its source in `_sources`, or `null` if it has none.
- `_sources`: the sources that items refer to, each with a name and URL.

After editing, check that the file still matches the model's classes:

```bash
python tests/test_items.py
```

## Project structure
| File | What it does |
| --- | --- |
| `app.py` | Streamlit web app (UI, result cards) |
| `clf.py` | Loads the trained DenseNet-121 model and returns the top-3 predictions |
| `model_final.pt` | Trained model weights |
| `items.json` | Disposal guidance, reuse ideas and carbon figures for each item |
| `tests/test_items.py` | Checks `items.json` covers every model class |
| `test.py` | Original training script |
| `Procfile`, `.python-version` | Heroku start command and Python version |

## Deploying to Heroku
The `dont-trash-me` Heroku app builds with the Python buildpack on the heroku-24 stack. It reads the Python version from `.python-version` and the start command from `Procfile`. Pushing or merging to `main` deploys automatically.

## Inspiration
There has been a lot of waste generation over the past decade, and this is leading to global warming. Humans have, without a doubt, contributed the maximum towards global warming. However, some people have no clue that they're contributing to this global issue. Thus, hopefully, to help people make better, wiser and empathetic decisions, we came up with this app idea.

## What it does
It takes a photo as input, runs it through the machine learning model at the backend, and tells you what the object is, how to dispose of it (wet or dry waste, recycle, compost), how you can reuse it, and its carbon footprint.

## How we built it
- Haramrit began working on the machine learning model, while Simran was responsible for collecting the data and writeups. 
- First, we had to collect images and label them appropriately. For this, we found an already existing dataset on Kaggle, and we just modified its classes. We created multiple directories, one for each object and put train and test images in their respective directories. We used ~150 images for each object for the training process.
- For the model, we used DenseNet which is a well-known pre-trained CNN model. For training the model, we used Kaggle, since it allows GPU training, and images are trained faster using GPUs than using CPUs. (Our best model got a test accuracy of ~83%, however, the numbers are not very accurate as the dataset was quite small.)
- After training and saving the trained model, we used Streamlit to create a simple web app which serves as a GUI to upload an image which is then fed to the ML model. This model, if it is able to predict a given object with >70% confidence, it gives the desired output. If, however, it is not able to detect the image properly, it lets the user know that it was not able to detect the object in the uploaded image and fails gracefully.
- Then we configured our app for Heroku and deployed it on to the cloud.

## Challenges we ran into
- Had trouble figuring out installing PyTorch on Heroku
- Had to manually create the labels and put images in their respective directories - was very time consuming

## Accomplishments that we're proud of
- Being able to finish a project (almost 70-80%) which was completely outside our domain
- Got to work on an image classification project for the first time
- Hopefully our app plays a role, however small, to contribute to the well-being of this planet

## What we learned
- How to implement a simple image classifier using PyTorch
- How to sync well as a team

## What's next for Don't Trash Me
- Can work on expanding dataset, adding new objects, dataset is very small at the moment
- Add functionality to detect objects from a live camera stream (taking a single photo is supported now)
- Add multiple-image upload functionality
- City-specific disposal guidance (rules and collection services vary across Indian cities)
