from config import get_args
from utils.data_loader import load_csv_data
from train import train_val_test

if __name__ == "__main__":
    args = get_args()
    print("===== TimesNet Running Config =====")
    for k, v in vars(args).items():
        print(f"{k}: {v}")
    print("==================================")
    train_loader, val_loader, test_loader, train_mean, train_std = load_csv_data(args)
    train_val_test(args, train_loader, val_loader, val_loader, train_mean, train_std)