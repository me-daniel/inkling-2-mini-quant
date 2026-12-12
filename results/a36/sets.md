# Amendment 36: the fresh chat set Fc and the tool traces

Built by `scripts/fresh-sets.py`.

- Fc prompts: 720 (single 504, two-turn 180, long 36); sha256 171fd45953999f2ed2f1bc24adede3668ca46ce1b1c6203ba2b7bf44a5a041eb
- Tool prompts: 200 (A 100, B 100; multi 100); sha256 0cc44743de9cca4d922f31018198efa5ec7133bc838106358921bf0c7870512b
- Dropped for a shared 13-gram: chat 252, tools 19
- data/Fc-1.txt: 117 conversations, 65,070 tokens (HF tokenizer), sha256 b97b4b1b73724b103100fcdcb08e4d9a988be6e88b5dcf3b0a67888fd7061d0c
- data/Fc-2.txt: 92 conversations, 65,178 tokens (HF tokenizer), sha256 1ae07cbf1967a889d97d22f39d1ded9e1aca0a14071bdd308f55fe2cd08fe942
- data/Fc-3.txt: 129 conversations, 65,214 tokens (HF tokenizer), sha256 e876c47f44d79fdf8401426e4d9285fd3301256ac449fd766eaf120a0d8eca73
- data/Fc-4.txt: 67 conversations, 65,053 tokens (HF tokenizer), sha256 9eb215a32d71be8710eac6f198ef7033f8b61b7d095ab5104b818e6caba55a13
- data/Fc-5.txt: 71 conversations, 65,338 tokens (HF tokenizer), sha256 d8395a7d229be0321283ca258889e8ebfe1484e161540e46e83adb8a58dbddd3
- data/Fc-6.txt: 58 conversations, 64,892 tokens (HF tokenizer), sha256 76b98438fd67b8a03ba68920e8b8c0016c8b815a7209d09772875ed4ae83d6f1
- data/Fc-7.txt: 46 conversations, 63,512 tokens (HF tokenizer), sha256 98765ebb92225d7bbe0786a54c3df754bdabcd13559494053c8577a5988091e5
- data/Fc-8.txt: 59 conversations, 64,515 tokens (HF tokenizer), sha256 5a87718dfb1f4440fc8808ca64edfdbfe9974c45a617d1ce3a0465e89a9786a4
- data/Fc-9.txt: 47 conversations, 62,516 tokens (HF tokenizer), sha256 18d7b35f5e6d765bbbf58a16cd30b1447c2aa3574cda75d94082eaa0364fde60
- data/Fc-10.txt: 10 conversations, 61,903 tokens (HF tokenizer), sha256 d038e4f690b0aef5aa64a6465d542fd81880883a20d23d9642e7e2cf48374c3f
- data/Fc-11.txt: 9 conversations, 61,380 tokens (HF tokenizer), sha256 3b11968aa31cf9a14192b99c8a6dee4ea5e33446555d8668a1150b0c1cc66f24
- data/Fc-12.txt: 10 conversations, 62,225 tokens (HF tokenizer), sha256 fdec584cec472cec6dfd6bad03ebdf2c22ae4f1dded09e716b4a1e77229ac48f
- data/Fc-13.txt: 5 conversations, 34,473 tokens (HF tokenizer), sha256 15daa20e2c416365910013e83867f04cc3a41d1d4cedcb63d7a7654a059680c8
- data/tools-A.txt: 100 conversations, 127,611 tokens (HF tokenizer), sha256 72c28e7ade88b96e640a9dc865431e4cca087a30da1b8781fde7e6651313c7a8
- data/tools-B.txt: 39 conversations, 51,755 tokens (HF tokenizer), sha256 8329d97dcbad333a02033362b6db2f5322e1db797dcd4ad3f9b98fbfa62e97bb
- Turns that hit the 1,024-token cap: 239
