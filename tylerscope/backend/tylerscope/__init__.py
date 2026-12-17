"""tylerscope: a local web app for comparing what different prompts do inside an MLX model.

Layout of the backend package:
    models.py   the list of models the app offers in its model picker
    engine.py   loads a model, generates text, and captures attention / MLP tensors
    runs.py     keeps finished runs (and recently captured layers) in memory
    visuals.py  STUBS for the derived numbers the visual panels will eventually draw
    app.py      the FastAPI web server the React frontend talks to
"""
