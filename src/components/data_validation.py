import matplotlib.pyplot as plt
import seaborn as sns

from typing import List

from pathlib import Path
import os
from PIL import Image

import tqdm 


class DataValidation:
    def __init__(self, config) -> None:
        self.config = config 
        self.raw_dir_path = self.config.data_paths.raw_dir_path
        self.train_dir_path = self.raw_dir_path / "train"
        self.test_dir_path = self.raw_dir_path / "test"
    
    def check_paths(self):
        if not self.raw_dir_path.exists():
            print(f"Path Error coun't found {self.raw_dir_path}")
            raise FileExistsError(f"Path Error coun't found {self.raw_dir_path}")

        if not self.train_dir_path.exists():
            print(f"Path Error coun't found {self.train_dir_path}")
            raise FileExistsError(f"Path Error coun't found {self.train_dir_path}")
        
        if not self.test_dir_path.exists():
            print(f"Path Error coun't found {self.test_dir_path}")
            raise FileExistsError(f"Path Error coun't found {self.test_dir_path}")
    
    def check_class(self):
        expected_class = set(self.config.data_validation.expected_classes)
        train_class = set(os.listdir(self.train_dir_path))
        test_class = set(os.listdir(self.test_dir_path))

        if train_class != expected_class:
            print(f"ValueError train class mismatch")
            print(f"expected class: {expected_class}")
            print(f"train class: {train_class}")
            raise ValueError(f"train class mismatch")
        
        if test_class != expected_class:
            print(f"ValueError test class mismatch")
            raise ValueError(f"ValueError test class mismatch")
    
    def check_extension(self, img_path_list):
        extension = self.config.data_validation.allowed_extensions
        
        for img in img_path_list:
            if img.suffix not in extension:
                print(f"ValueError {img.suffix} is not allowed")
                raise ValueError(f"ValueError {img.suffix} is not allowed")
    
    def check_img(self, img_path_list):
            
            currupted_files = []
            
            for img in img_path_list:
                try:
                    with Image.open(img) as img:
                        img.load()
                except Exception:
                    currupted_files.append(str(img))
                    print(f"Corrupted or invalid image: {img}")
            
            return currupted_files
            

    def run(self):
        
        # checks the paths 
        self.check_paths()

        # check classes in train and test
        self.check_class()

        result = {}
        splits = self.config.data_validation.splits
        classes = self.config.data_validation.expected_classes
        
        train_class_dist = {}
        test_class_dist = {}

        currupted_files = []

        for split in splits:
            for cls in classes:
                cls_path = self.raw_dir_path / split / cls 
                img_path = list(cls_path.glob("*"))

                if len(img_path) == 0:
                    print(f"{split}/{cls} is empty")
                else:
                    if split == "train":
                        train_class_dist[cls] = len(img_path)
                    else:
                        test_class_dist[cls] = len(img_path)
                
                self.check_extension(img_path)

                currupted_files.extend(self.check_img(img_path))
        
        if currupted_files:
            print(f"Found {len(currupted_files)} corrupted images.")
            raise ValueError(f"Found {len(currupted_files)} corrupted images.")
        

        result["train_class_distr"] = train_class_dist
        result["test_class_distr"] = test_class_dist
        result["currupted_files"] = currupted_files

        return result








         






        




