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

        //构造函数
        public Tensor(int rows, int cols, double[] data, Tensor[] parents)
        {
            if (data.Length != rows * cols)
            {
                throw new ArgumentException("Data length does not match the specified dimensions.");
            }
            Rows = rows;
            Cols = cols;
            Data = data;
            Grad = new double[rows * cols];
            Parents = parents;
        }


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

        //加法
        public Tensor Add(Tensor other)
        {
            //广播
            if (other.Rows == 1 && other.Cols == this.Cols)
            {
                var tensor = new Tensor(this.Rows, this.Cols, new double[this.Data.Length], [this, other]);
                for (int i = 0; i < this.Rows; i++)
                {
                    for (int j = 0; j < this.Cols; j++)
                    {
                        tensor.Data[i * tensor.Cols + j] = this.Data[i * this.Cols + j] + other.Data[j];
                    }
                }
                tensor.BackwardAction = () =>
                {
                    for (int i = 0; i < this.Rows; i++)
                    {
                        for (int j = 0; j < this.Cols; j++)
                        {
                            this.Grad[i * this.Cols + j] += tensor.Grad[i * tensor.Cols + j];
                            other.Grad[j] += tensor.Grad[i * tensor.Cols + j];
                        }
                    }
                };
                return tensor;
            }

            //正常加
            if (this.Rows != other.Rows || this.Cols != other.Cols)
            {
                throw new ArgumentException("Tensors must have the same shape for addition.");
            }

            var result = new Tensor(this.Rows, this.Cols, new double[this.Data.Length], [this, other]);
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

        //交叉熵损失
        public Tensor CrossEntropyLoss(List<int> targetIds)
        {
            if (targetIds.Count != this.Rows) throw new ArgumentException("长度不一");
            var T = this.Rows;
            var V = this.Cols;
            foreach (var targetId in targetIds)
            {
                if (targetId >= 0 && targetId <= (V - 1))
                {
                    continue;
                }
                throw new ArgumentException("希腊奶");
            }

            var probs = new double[T * V];
            double totalLoss = 0;

            for( var r = 0; r < T; r ++)
            {
                var maxVal = this.Data.Skip(r * V).Take(V).Max();
                double sumExp = 0;
                for (var c = 0; c < V;c++)
                {
                    var e = Math.Exp(this.Data[r * V + c] - maxVal);
                    probs[r * V + c] = e;
                    sumExp += e;
                }

                for (var c = 0; c < V;c++)
                {
                    probs[r * V + c] /= sumExp;
                }

                var target = targetIds[r];
                var lossRow = -(this.Data[r * V + target] - maxVal - Math.Log(sumExp));
                totalLoss += lossRow;

            }

            var result = new Tensor(1, 1, [totalLoss / T], [this]);

            result.BackwardAction = () =>
            {
                for(var r = 0; r < T; r++)
                {
                    for(var c = 0; c < V; c++)
                    {
                        var p = probs[r * V + c];
                        if(c == targetIds[r])
                        {
                            this.Grad[r * V + c] += result.Grad[0] * (p - 1.0) / T;
                        }
                        else
                        {
                            this.Grad[r * V + c] += result.Grad[0] * p / T;
                        }
                    }
                }
            };
            return result;

        }

        //求和返回一个标量张量
        public Tensor Sum()
        {
            
            double sum = 0;
            for (int i = 0; i < this.Data.Length; i++)
            {
                sum += this.Data[i];
            }
            var result = new Tensor(1, 1, [sum], [this]);
            result.BackwardAction = () =>
            {
                for (int i = 0; i < this.Data.Length; i++)
                {
                    this.Grad[i] += result.Grad[0];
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

            var result = new Tensor(this.Rows, other.Cols, new double[this.Rows * other.Cols], [this, other]);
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
            
            //委托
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

        // 词向量查找，将整数token列表映射为对应的词向量表示
        public Tensor EmbeddingLookup(List<int> tokenIds)
        {
            //词表维度
            var dModel = this.Cols; //取出词向量的维度
            var result = new Tensor(tokenIds.Count, dModel, new double[tokenIds.Count * dModel], [this]);
            //遍历tokenIds，
            for(int row = 0; row < tokenIds.Count; row++)
            {
                var tokenId = tokenIds[row];
                if (tokenId < 0 || tokenId >= this.Rows)
                {
                    throw new ArgumentException("Token IDs exceed the available embedding vectors.");
                }
                for (int col = 0;col < dModel; col++)
                {
                    result.Data[row * dModel + col] = this.Data[tokenId * dModel + col];
                }
            }

            result.BackwardAction = () =>
            {
                for (int row = 0; row < tokenIds.Count; row ++)
                {
                    var tokenId = tokenIds[row];
                    for (int col = 0; col < dModel; col++)
                    {
                        this.Grad[tokenId * dModel + col] += result.Grad[row * dModel + col];
                    }
                }
            };

            return result;
        }

        //转置矩阵
        public Tensor Transpose()
        {
            var result = new Tensor(this.Cols, this.Rows, new double[this.Data.Length], [this]);
            for(var row = 0; row < this.Rows;row++)
            {
                for (var col = 0; col < this.Cols; col++)
                {
                    result.Data[col * result.Cols + row] = this.Data[row * this.Cols + col];
                }
            }

            result.BackwardAction = () =>
            {
                for(var row = 0;row < this.Rows;row++)
                {
                    for (var col = 0;col < this.Cols;col++)
                    {
                        this.Grad[row * this.Cols + col] += result.Grad[col * result.Cols + row]; 
                    }
                }
            };

            return result;
        }

        //乘标量
        public Tensor Scale(double factor)
        {
            var result = new Tensor(this.Rows, this.Cols, new double[this.Data.Length], [this]);
            for(var i = 0; i < this.Data.Length; i++)
            {
                result.Data[i] = this.Data[i] * factor;
            }

            result.BackwardAction = () =>
            {
                for (var i = 0; i < this.Data.Length; i++)
                {
                    this.Grad[i] += result.Grad[i] * factor;
                }
            };

            return result;
        }


        public  Tensor CausalSoftmax()
        {
            if(this.Rows != this.Cols)
            {
                throw new  ArgumentException("长宽必须相等");
            }

            var result = new Tensor(this.Rows, this.Cols, new double[this.Rows * this.Cols], [this]);
            for(var row = 0; row < this.Rows; row++)
            {
                double sumExp = 0;
                var maxVal = this.Data.Skip(row * this.Cols).Take(row + 1).Max();
                for (var col = 0;col <= row; col++)
                {
                    var e = Math.Exp(this.Data[row * this.Cols + col] - maxVal);
                    result.Data[row * this.Cols + col] = e;
                    sumExp += e;
                }

                for (var col = 0;col <= row;col++)
                {
                    result.Data[row * this.Cols + col] /= sumExp;
                }

            }

            result.BackwardAction = () =>
            {
                for (var row = 0; row < this.Rows; row++)
                {
                    double dot = 0; 
                    for(var col = 0;col <= row; col++)
                    {
                        dot += result.Data[row * result.Rows + col] * result.Grad[row * result.Rows + col];
                    }
                    for (var col = 0; col <= row; col++)
                    {
                        this.Grad[row * result.Rows + col] += result.Data[row * result.Rows + col] * (result.Grad[row * result.Rows + col] - dot);
                    }
                }
            };

            return result;
        }

        //激活函数GELU
        public Tensor GELU()
        {
            var C = Math.Sqrt(2.0 / Math.PI);
            var result = new Tensor(this.Rows, this.Cols, new double[this.Data.Length], [this]);
            for (int i = 0; i < this.Data.Length; i++)
            {
                var x = this.Data[i];
                var u = C * (x + 0.044715 * (x * x * x));
                var t = Math.Tanh(u);
                var y = 0.5 * x * (1 + t);
                result.Data[i] = y;
            }

            result.BackwardAction = () =>
            {
                for (int i = 0; i < this.Data.Length; i++)
                {
                    var x = this.Data[i];
                    var u = C * (x + 0.044715 * (x * x * x));
                    var t = Math.Tanh(u);
                    var sech2 = 1 - t * t;
                    var dy_dx = 0.5 * (1 + t + x * sech2 * C * (1 + 3 * 0.044715 * x * x));
                    this.Grad[i] += result.Grad[i] * dy_dx;
                }
            };
            return result;
        }

        //归一化
        public Tensor LayerNorm(Tensor gamma , Tensor beta , double eps = 1e-5)
        {
            if (beta.Data.Length != this.Cols || gamma.Data.Length != this.Cols || beta.Rows != 1 || gamma.Rows != 1)
            {
                throw new ArgumentException("The gamma and beta is cols not equals");
            }
            var result = new Tensor(this.Rows, this.Cols, new double[this.Data.Length], [this, gamma, beta]);

            //局部数组给闭包捕获
            var invStds = new double[this.Rows];
            var xHats = new double[this.Rows * this.Cols];
            //遍历每一行
            for (var row = 0; row < this.Rows; row++)
            {
                //行平均
                var mean = this.Data.Skip(row * this.Cols).Take(this.Cols).Average();
                //行方差
                var variance = this.Data.Skip(row * this.Cols).Take(this.Cols).Select(t => (t - mean) * (t - mean)).Average();
                var invStd = 1 / Math.Sqrt(variance + eps);

                invStds[row] = invStd;
                for (var col = 0; col < this.Cols; col++)
                {
                    var x = this.Data[row * this.Cols + col];
                    var xHat = (x - mean) * invStd;
                    result.Data[row * this.Cols + col] = xHat * gamma.Data[col] + beta.Data[col];
                    xHats[row * this.Cols + col] = xHat;
                }
            }
            //反向传播
            result.BackwardAction = () =>
            {
                for (var row = 0; row < result.Rows; row++)
                {
                    var invStd = invStds[row];
                    var dhxs = new double[result.Cols];
                    double sumDxHat = 0;
                    double sumDxHatXHat = 0;
                    for (var col = 0; col < result.Cols; col++)
                    {
                        beta.Grad[col] += result.Grad[row * result.Cols + col];
                        gamma.Grad[col] += xHats[row * result.Cols + col] * result.Grad[row * result.Cols + col];
                        dhxs[col] = result.Grad[row * result.Cols + col] * gamma.Data[col];
                        sumDxHat += result.Grad[row * result.Cols + col] * gamma.Data[col];
                        sumDxHatXHat += result.Grad[row * result.Cols + col] * xHats[row * result.Cols + col] * gamma.Data[col]; 
                    }

                    var meanDxHat = sumDxHat / result.Cols;
                    var meanDxHatXHat = sumDxHatXHat / result.Cols;

                    for (var col = 0; col < result.Cols; col++)
                    {
                        this.Grad[row * result.Cols + col] += invStd * (dhxs[col] - meanDxHat - xHats[row * result.Cols + col] * meanDxHatXHat);
                    }
                }
            };
            return result;
        }

        //反向传播
        public void Backward()
        {
            if (this.Cols != 1 || this.Rows != 1)
            {
                throw new InvalidOperationException("Backward can only be called on a scalar tensor.");
            }

            var visited = new HashSet<Tensor>();
            var order = new List<Tensor>();
            BuildOrder(this, visited, order);

            this.Grad[0] = 1.0; // Initialize the gradient of the output tensor to 1
            //Console.WriteLine($"----------------------------------------------------");
            for (int i = order.Count - 1; i >= 0; i--)
            {
                var node = order[i];
                node.BackwardAction?.Invoke();
                //Console.WriteLine($"index: {i}");
                //Console.WriteLine($"Tensor ({node.Rows}x{node.Cols}) Backward:");
                //Console.WriteLine($"Data: {string.Join(", ", node.Data)}");
                //Console.WriteLine($"Grad: {string.Join(", ", node.Grad)}");
                //Console.WriteLine($"----------------------------------------------------");
            }

        }

        //清零梯度
        public void ZeroGrad()
        {
            Array.Clear(Grad, 0, Grad.Length);
        }

        //触发排序构建
        private void BuildOrder(Tensor node, HashSet<Tensor> visited, List<Tensor> order)
        {
            //递归出口
            if (visited.Contains(node))return;

            //递归遍历父节点，构建拓扑排序
            visited.Add(node);
            foreach(var parent in node.Parents)
            {
                BuildOrder(parent, visited, order);
            }
            order.Add(node);
        }

        //随机张量
        public static Tensor Random(int rows, int cols, Random rng, double scale = 0.1)
        {
            var result = new Tensor(rows, cols, new double[rows * cols],[]);
            for(var i  = 0; i < result.Data.Length; i++)
            {
                result.Data[i] = (rng.NextDouble() * 2.0 - 1.0) * scale;
            }
            return result;
        }

        //零张量
        public static Tensor Zeros(int rows,int cols)
        {
            var result = new Tensor(rows, cols, new double[rows * cols], []);
            for (var i = 0; i < result.Data.Length; i++)
            {
                result.Data[i] = 0;
            }
            return result;
        }


        //1张量
        public static Tensor Ones(int rows, int cols)
        {
            var result = new Tensor(rows, cols, new double[rows * cols], []);
            for (var i = 0; i < result.Data.Length; i++)
            {
                result.Data[i] = 1;
            }
            return result;
        }
    }
}
