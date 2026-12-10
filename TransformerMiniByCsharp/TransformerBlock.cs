using System;
using System.Collections.Generic;
using System.Text;

namespace TransformerMiniByCsharp
{
    public class TransformerBlock
    {
        private int _dModel;
        private Random _rng;
        private int hiddenDim => _dModel * 4;


        public Tensor Ln1Gamma { get; set; }
        public Tensor Ln1Beta { get; set; }

        public SingleHeadAttention Attention { get; set; }
        public Tensor Ln2Gamma { get; set; }
        public Tensor Ln2Beta { get; set; }

        public Tensor W1 { get; set; }
        public Tensor B1 { get; set; }
        public Tensor W2 { get; set; }
        public Tensor B2 { get; set; }

        public List<Tensor> Parameters() => [Ln1Gamma, Ln1Beta, Ln2Gamma, Ln2Beta, W1, B1, W2, B2, .. Attention.Parameters()];

        //构造函数
        public TransformerBlock(int dModel,Random rng)
        {
            _rng = rng;
            _dModel = dModel;

            Ln1Gamma = Tensor.Ones(1, _dModel);
            Ln1Beta = Tensor.Zeros(1, _dModel);

             Attention = new SingleHeadAttention(_dModel, _rng);
            Ln2Gamma = Tensor.Ones(1, _dModel);
            Ln2Beta = Tensor.Zeros(1, _dModel);

            W1 = Tensor.Random(_dModel, hiddenDim, _rng, 1.0 / Math.Sqrt(_dModel));
            B1 = Tensor.Zeros(1, hiddenDim);
            W2 = Tensor.Random(hiddenDim, _dModel, _rng, 1.0 / Math.Sqrt(hiddenDim));
            B2 = Tensor.Zeros(1, _dModel);

        }

        public Tensor Forward(Tensor x)
        {
            x = x.Add(Attention.Forward(x.LayerNorm(Ln1Gamma, Ln1Beta)));
            var h = x.LayerNorm(Ln2Gamma, Ln2Beta).MatMul(W1).Add(B1).GELU().MatMul(W2).Add(B2);
            return x.Add(h);
        }
    }
}
