.PHONY: install task1 task2 demo clean

install:
	pip install -r requirements.txt

# Train, predict and explain Task 1 (animal classification)
task1:
	python -m imageclf.cli all --config configs/task1.yaml

# Train, predict and explain Task 2 (bird species)
task2:
	python -m imageclf.cli all --config configs/task2.yaml

# Launch the interactive Gradio demo
demo:
	python app.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
