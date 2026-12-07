using System;
using System.Collections.Generic;
using System.Text;

namespace TransformerMiniByCsharp
{
    public  class CharTokenizer
    {
        //映射表，将字符映射为对应的整数token
        private  readonly Dictionary<char, int> _charToTokenMap = [];
        //反向映射表，将整数token映射为对应的字符
        private  readonly Dictionary<int, char> _tokenToCharMap = [];

        public int VocabSize => _charToTokenMap.Count; 

        //构造函数，初始化字符映射表
        public CharTokenizer(string corpus)
        {
            foreach (char c in corpus)
            {
                if(!_charToTokenMap.ContainsKey(c))
                {
                    int count = _charToTokenMap.Count;
                    _charToTokenMap[c] = count ;
                    _tokenToCharMap[count] = c;
                }
            }

        }


        //将输入的字符串进行分词，返回对应的整数token列表
        public List<int> Tokenize(string text)
        {
            List<int> tokens = new List<int>();
            foreach (char c in text)
            {
                if (_charToTokenMap.TryGetValue(c, out int token))
                {
                    tokens.Add(token);
                }
                else
                {
                    throw new ArgumentException($"Character '{c}' not found in the tokenizer vocabulary.");
                }
            }
            return tokens;
        }

        //将整数token列表进行反分词，返回对应的字符列表
        public string Detokenize(List<int> tokens)
        {
            var s = new StringBuilder();
            foreach (var token in tokens)
            {
                if (_tokenToCharMap.TryGetValue(token, out char c))
                {
                    s.Append(c);
                }
                else
                {
                    throw new ArgumentException($"Token '{token}' not found in the tokenizer vocabulary.");
                }
            }
            return s.ToString();
        }

        //打印字符映射表
        public  void PrintCharToTokenMap()
        {
            foreach (var kvp in _charToTokenMap)
            {
                Console.WriteLine($"Character: {kvp.Key}, Token: {kvp.Value}");
            }
        }

     


    }
}
