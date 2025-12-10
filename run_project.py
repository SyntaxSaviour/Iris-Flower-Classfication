#!/usr/bin/env python3
"""
Run Script for Iris Flower Classification Project
"""
import os
import subprocess
import sys

def main():
    print("Iris Flower Classification Project")
    print("=" * 40)
    print("Choose an option:")
    print("1. Run complete analysis (notebooks/iris_classification.py)")
    print("2. Run simple classifier (models/simple_classifier.py)")
    print("3. View README")
    print("4. Exit")
    
    choice = input("\nEnter your choice (1-4): ")
    
    if choice == "1":
        print("\nRunning complete analysis...")
        os.chdir("notebooks")
        subprocess.run([sys.executable, "iris_classification.py"])
    elif choice == "2":
        print("\nRunning simple classifier...")
        os.chdir("models")
        subprocess.run([sys.executable, "simple_classifier.py"])
    elif choice == "3":
        print("\nDisplaying README...")
        with open("README.md", "r") as f:
            print(f.read())
    elif choice == "4":
        print("Goodbye!")
        sys.exit(0)
    else:
        print("Invalid choice. Please run the script again and select a valid option.")

if __name__ == "__main__":
    main()