using System;
using System.Collections.Generic;
using System.Text;

namespace TransformerMiniByCsharp
{
    public class Tensor
    {
        //行列
        public int Rows { get; private set; }
        public int Cols { get; private set; }

        //数据
        public double[] Data { get; private set; } = [];

        public double[] Grad { get; private set; } = [];

        //前推导
        public Tensor[] Parents { get; private set; } = [];



        //根据行列获取
        public double GetData(int row, int col) => Data[row * Cols + col];

        //根据行列设置
        public void SetData(int row, int col, double value) => Data[row * Cols + col] = value;

        //根据行列获取梯度
        public double GetGrad(int row, int col) => Grad[row * Cols + col];
        //根据行列设置梯度
        public void SetGrad(int row, int col, double value) => Grad[row * Cols + col] = value;

        //委托
        public Action? BackwardAction = null;

        //相加操作
        public Tensor Add(Tensor other)
        {
            if (this.Rows != other.Rows || this.Cols != other.Cols)
            {
                throw new ArgumentException("Tensors must have the same shape for addition.");
            }
            var result = new Tensor
            {
                Rows = this.Rows,
                Cols = this.Cols,
                Data = new double[this.Data.Length],
                Grad = new double[this.Data.Length],
                Parents = [this, other]
            };
            for (int i = 0; i < this.Data.Length; i++)
            {
                result.Data[i] = this.Data[i] + other.Data[i];
            }

            result.BackwardAction = () =>
            {
                for (int i = 0; i < this.Data.Length; i++)
                {
                    this.Grad[i] += result.Grad[i];
                    other.Grad[i] += result.Grad[i];
                }
            };
            return result;
        }


        //乘法
        public Tensor MatMul(Tensor other)
        {
            if (this.Cols != other.Rows)
            {
                throw new ArgumentException("Incompatible tensor shapes for multiplication.");
            }

            var result = new Tensor
            {
                Rows = this.Rows,
                Cols = other.Cols,
                Data = new double[this.Rows * other.Cols],
                Grad = new double[this.Rows * other.Cols],
                Parents = [this, other]
            };

            //遍历自己的行
            for (int i = 0; i < this.Rows; i++)
            {
                //遍历乘以目标的列
                for (int j = 0; j < other.Cols; j++)
                {
                    //计算点积
                    double sum = 0;
                    for (int k = 0; k < this.Cols; k++)
                    {
                        sum += this.Data[i * this.Cols + k] * other.Data[k * other.Cols + j];
                    }
                    result.Data[i * result.Cols + j] = sum;
                }
            }

            //反向传播委托
            result.BackwardAction = () =>
            {
                for (int i = 0; i < this.Rows; i++)
                {
                    for (int j = 0; j < other.Cols; j++)
                    {
                        for (int k = 0; k < this.Cols; k++)
                        {
                            this.Grad[i * this.Cols + k] += result.Grad[i * result.Cols + j] * other.Data[k * other.Cols + j];
                            other.Grad[k * other.Cols + j] += result.Grad[i * result.Cols + j] * this.Data[i * this.Cols + k];
                        }
                    }
                }
            };

            return result;
        }

        //反向传播
        public void Backward()
        {
            if (BackwardAction != null)
            {
                if(this.Cols != 1 || this.Rows != 1)
                {
                    throw new InvalidOperationException("Backward can only be called on a scalar tensor.");
                }

                this.Grad[0] = 1.0; 
                BackwardAction.Invoke();
                foreach (var parent in Parents)
                {
                    parent.Backward();
                }
            }
        }

        //清零梯度
        public void ZeroGrad()
        {
            Array.Clear(Grad, 0, Grad.Length);
        }

    }
}
