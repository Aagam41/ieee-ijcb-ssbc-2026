#!/usr/bin/env python3

"""
Usage instructions:
Run this script from the command line to check your SSBC 2026 submission.

1. Ensure you have the expected files list 'expected_files.json' (packaged alongside script) in your working directory.

2. Run the script:
	python check_submission.py path/to/your/submission.zip
	OR
	python check_submission.py path/to/your/submission_folder

The script will check for the correct directory structure, expected files, and image formats.
It does not modify or delete your ZIP file.
"""

import argparse
from collections import defaultdict
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

try:
	import numpy as np
except ImportError as e:
	raise ImportError("Error: numpy is required to run this script. Please install it with 'pip install numpy'.") from e
try:
	from PIL import Image
except ImportError as e:
	raise ImportError("Error: Pillow is required to run this script. Please install it with 'pip install pillow'.") from e


# ANSI escape codes for coloring terminal output
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
RESET = '\033[0m'


def check_submission(submission_path, expected_files_path, limit=5):
	temp_dir = None
	submission_path = Path(submission_path)

	if not submission_path.exists():
		print(f"{RED}Error: Submission path {submission_path} does not exist.{RESET}")
		return False

	# 1. Handle ZIP extraction to a temporary directory
	if submission_path.is_file() and submission_path.suffix.lower() == '.zip':
		temp_dir = Path(tempfile.mkdtemp())
		print("Extracting ZIP to temporary directory...")
		try:
			with zipfile.ZipFile(submission_path, 'r') as zip_ref:
				zip_ref.extractall(temp_dir)
			base_dir = temp_dir
		except zipfile.BadZipFile:
			print(f"{RED}Error: Invalid ZIP file.{RESET}")
			shutil.rmtree(temp_dir)
			return False
	elif submission_path.is_dir():
		base_dir = submission_path
	else:
		print(f"{RED}Error: Submission must be a ZIP file or a directory.{RESET}")
		return False

	try:
		# 2. Load expected files
		expected_files_path = Path(expected_files_path)
		if not expected_files_path.is_file():
			print(f"{RED}Error: Expected files list '{expected_files_path}' not found.{RESET} Ensure it is in your working directory or provide the path to it explicitly via the -e flag.")
			return False

		with open(expected_files_path, 'r') as f:
			expected_data = json.load(f)

		# Automatically fix single nested directory (e.g., if they zipped a folder instead of its contents)
		content = list(base_dir.iterdir())
		if len(content) == 1 and content[0].is_dir():
			root_dir = content[0]
			print(f"Detected single nested directory: {root_dir.name}. Checking its contents.")
		else:
			root_dir = base_dir

		datasets = ['MOBIUS', 'SMD+SLD', 'SynMOBIUS']
		subfolders = ['Predictions', 'Binarised']

		# Group errors by category
		errors = defaultdict(list)
		warnings = []
		empty_preds_flag = False

		# 3. Check Directory Structure and Files
		for dataset in datasets:
			dataset_dir = root_dir/dataset
			if not dataset_dir.is_dir():
				errors['dir_dataset'].append(dataset)
				continue

			expected_files_for_dataset = set(expected_data.get(dataset, []))

			for subfolder in subfolders:
				sub_dir = dataset_dir/subfolder
				if not sub_dir.is_dir():
					errors['dir_subfolder'].append(f"{dataset}/{subfolder}")
					continue

				# Get all PNG files in this subdirectory
				found_files = [f for f in sub_dir.iterdir() if f.is_file()]

				# Check for empty Predictions directory
				if subfolder == 'Predictions' and len(found_files) == 0:
					empty_preds_flag = True
					warnings.append(f"The '{dataset}/Predictions' directory is empty.")
					continue

				found_file_names = {f.name for f in found_files}

				# Check for missing or extra files
				missing_files = expected_files_for_dataset - found_file_names
				extra_files = found_file_names - expected_files_for_dataset

				if missing_files:
					errors['missing_files'].extend([f"{dataset}/{subfolder}/{m}" for m in missing_files])
				if extra_files:
					errors['extra_files'].extend([f"{dataset}/{subfolder}/{e}" for e in extra_files])

				# Check file extensions and content
				for f in found_files:
					if f.suffix.lower() != '.png':
						errors['invalid_ext'].append(str(f.relative_to(root_dir)))
						continue

					try:
						img = Image.open(f)
						arr = np.array(img)
						unique = np.unique(arr)

						if subfolder == 'Predictions':
							# Predictions should NOT be binary
							if len(unique) <= 2 and (img.mode == '1' or set(unique).issubset({0, 255})):
								errors['pred_binary'].append(str(f.relative_to(root_dir)))
							# Predictions should NOT be RGB
							if arr.ndim > 2 and not all(np.all(pixel == pixel[0]) for row in arr for pixel in row):
								errors['pred_rgb'].append(str(f.relative_to(root_dir)))

						elif subfolder == 'Binarised':
							# Binarised masks should be strictly binary
							if len(unique) > 2 or (img.mode != '1' and not set(unique).issubset({0, 255})):
								errors['bin_not_binary'].append(str(f.relative_to(root_dir)))
					except Exception as e:
						errors['read_error'].append(f"{f.relative_to(root_dir)} ({str(e)})")

		# 4. Report results
		if errors:
			error_messages = {
				'dir_dataset': "Missing evaluation dataset directories",
				'dir_subfolder': "Missing subdirectories",
				'missing_files': "Missing expected files",
				'extra_files': "Unexpected extra files",
				'invalid_ext': "Files with invalid extensions (only .png allowed)",
				'pred_binary': "Binary prediction files (should be greyscale probabilistic)",
				'pred_rgb': "Colour prediction files (should be greyscale probabilistic)",
				'bin_not_binary': "Non-binary masks in Binarised folders",
				'read_error': "Files that could not be read"
			}

			for err_key, msg in error_messages.items():
				if err_key in errors:
					err_list = errors[err_key]
					if limit <= 0 or len(err_list) <= limit:
						print(f"{RED}{msg}{RESET}: {err_list}")
					else:
						print(f"{RED}{msg}{RESET} (listing {limit}/{len(err_list)}): {err_list[:limit]}")
			return False
		else:
			if warnings:
				print(f"\n{YELLOW}Warnings:{RESET}")
				for warn in warnings:
					print(f" - {warn}")

			if empty_preds_flag:
				print(f"\n{YELLOW}Submission OK only if the greyscale probabilistic masks could not be generated from your model.{RESET}")
			else:
				print(f"\n{GREEN}Submission OK{RESET}")
			return True

	finally:
		# Cleanup temporary directory if we extracted a ZIP
		if temp_dir and temp_dir.exists():
			shutil.rmtree(temp_dir)


if __name__ == '__main__':
	parser = argparse.ArgumentParser(description="Check SSBC 2026 submission structure and format.")
	parser.add_argument('submission', type=str, help="Path to the submission ZIP file or directory.")
	parser.add_argument('-e', '--expected-files', type=str, default='expected_files.json', help="Path to the JSON file containing expected filenames for each dataset.")
	parser.add_argument('-l', '--limit', type=int, default=5, help="Max number of files to print in error messages (0 to print all).")

	args = parser.parse_args()

	success = check_submission(args.submission, args.expected_files, args.limit)
	if not success:
		sys.exit(1)
	sys.exit(0)