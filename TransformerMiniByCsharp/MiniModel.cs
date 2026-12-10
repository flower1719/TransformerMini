using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;

namespace TransformerMiniByCsharp
{
    public class MiniModel
    {
        private int _VocabSize;
        private int _DModel;
        private int _MaxSeqLen;
        private int _NumLayers;
        private Random _Rng;

        public Tensor TokenEmbedding { get; set; }
        public Tensor PosEmbedding { get; set; }
        public List<TransformerBlock> Blocks = [];

        public Tensor LnFinalGamma { get; set; }
        public Tensor LnFinalBeta;

        public Tensor LmHead { get; set; }
        public Tensor LmBias { get; set; }

        public MiniModel(int vocabSize, int dModel, int maxSeqLen, int numLayers, Random rng)
        {
            _VocabSize = vocabSize;
            _DModel = dModel;
            _MaxSeqLen = maxSeqLen;
            _NumLayers = numLayers;
            _Rng = rng;

            for(int i = 0; i< numLayers;i++)
            {
                Blocks.Add(new TransformerBlock(dModel, rng));
            }

            TokenEmbedding = Tensor.Random(_VocabSize, _DModel, _Rng, 0.1);
            PosEmbedding = Tensor.Random(_MaxSeqLen, _DModel, _Rng, 0.1);
            LnFinalGamma = Tensor.Ones(1, _DModel);
            LnFinalBeta = Tensor.Zeros(1, _DModel);
            LmHead = Tensor.Random(_DModel, _VocabSize, _Rng, 1.0 / Math.Sqrt(_DModel));
            LmBias = Tensor.Zeros(1, _VocabSize);
        }

        public List<Tensor> Parameters()
        {
            var result = new List<Tensor>();
            foreach(var black in Blocks)
            {
                result.AddRange(black.Parameters());
            }
            result.Add(TokenEmbedding);
            result.Add(PosEmbedding);
            result.Add(LnFinalGamma);
            result.Add(LnFinalBeta);
            result.Add(LmHead);
            result.Add(LmBias);


            return result;
        }

        public Tensor Forward(List<int> tokenIds)
        {
            if(tokenIds.Count > _MaxSeqLen)
            {
                throw new ArgumentException("输入大于指定输入数");
            }
            var tokEmb = TokenEmbedding.EmbeddingLookup(tokenIds);
            var posIds = Enumerable.Range(0, tokenIds.Count).ToList();
            var posEmb = PosEmbedding.EmbeddingLookup(posIds);
            var x = tokEmb.Add(posEmb);
            foreach (var block in Blocks) x = block.Forward(x);
            return x.LayerNorm(LnFinalGamma, LnFinalBeta).MatMul(LmHead).Add(LmBias);
        }
    }
}
