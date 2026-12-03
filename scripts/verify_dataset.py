import sys

if __name__ == "__main__":
    if "--full-food101" in sys.argv:
        from audit_food101 import main

        main()
    else:
        from food_assistant.ml.cli import verify_dataset

        verify_dataset()
