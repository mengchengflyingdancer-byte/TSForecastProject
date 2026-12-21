python run.py --data_path data/ETTh1.csv  \
              --features MS \
              --target_col OT \
              --seq_len 96 \
              --pred_len 1 \
              --batch_size 8 \
              --split_mode custom \
              --train_end_date 2017-12-31 \
              --val_end_date  2018-05-31\




#python run.py \
#--model_name timesnet \
#--task_name long_term_forecast \
#--split_mode custom \
#--train_end_date 2017-12-31 \
#--val_end_date 2018-08-31 \
#--embed sin_cos \
#--time_feat_dim 11 \
#--seq_len 96 \
#--pred_len 1 \
#--target_col OT \
#--alpha_loss 0.7 \
#--batch_size 8 \
#--epochs 50