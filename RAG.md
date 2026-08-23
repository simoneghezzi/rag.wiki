[Back to the RAG repo](https://github.com/simoneghezzi/rag)  
  
## Retrieval Augmented Generation (RAG), by Zain Hasan - Deeplearning.ai

Retrieval augmented generation means that an LLM gets help by a retriever, that queries a knowledge base for documents that can be relevant for the prompt; the retriever adds this information to the user prompt, to augment the LLM generating the response.  
The information is presented like for any other search engine, i.e. adds chunks of the original texts to the user prompt, for the LLM to process.  
The idea is to give the LLM access to information that the LLM was not trained on, i.e. private documents or a code base.  
The response is more grounded, up to date, and can cite sources, allowing the user to check them.  
  
<img width="762" height="343" alt="image" src="https://github.com/user-attachments/assets/79fefcd8-018b-4695-91b5-6fdb863b6a54" />
  
<img width="762" height="130" alt="image" src="https://github.com/user-attachments/assets/d9b36d36-3108-49e8-9926-be2c4dde7c14" />

The retriever is essentially a simple search engine: when you give it a prompt, the retriever ranks documents that are most relevant to the prompt and adds the full content of such documents to the prompt, typically in a json format, i.e. including metadata such as date, title, text, author, etc.  
Like with current search engines, this mechanism needs manual fine tuning at the moment.  
Also note that we are working with clean data already, i.e. documents are nicely stored as json. Real life requires steps to convert i.e. pdf documents to this format, and also be split in chunks that are digestible to the encoder.    
Typically, vector databases are used for fast retrieval, but it seems that relational databases could also be used, i.e. pgvector from Posgres, maybe Snowflake and Databricks also offer something or will soon do.  

### How retrieval works  
At high level, a retriever has access to a knowledge base, which is essentially a bunch of text files.  

To achieve this result, uses at least 4 complementary techniques to find the most relevant documents, given the prompt:    
  - Query re-writing: the prompt is re-written to be more in line with the knowledge base, and then embedded and compared with the documents
  - Keyword search (exact words)  
    - TF-IDF (original approach) --> BM25 (refined approach)  
  - Semantic search (overall meaning)  --> typically a BERT-based encoder
    - bi-encoder chunk-based (default) - fast but you don't leverage the attention between prompt and documents --> low quality
    - ColBERT (if quality is everything, i.e. Legal and Medical) - uses attention but saves a ton of vectors --> lots of storage
    - cross-encoder (final re-ranking) - uses attention because both prompt and document are encoded at user prompt --> slow
  - Metadata filtering (date, user profile, user location, IAM, graph charts, etc.) to narrow down results from the previous two methods   

On top of those, one can be creative and add other techniques to improve both the input and/or the output.
Think of google's page rank: it has nothing to do with the actual content, but ranks pages based on how popular they are.     
For a Legal LLM, think of supreme court rulings citing other rulings; these rulings are more important if they get cited more often than others.
  
Each has pros and cons, and their use in combination improves performance.  
  
<img width="490" height="428" alt="image" src="https://github.com/user-attachments/assets/d4751fe8-be6e-4960-b355-ed08cb66ded1" />  
  
**Metadata filtering** is the easiest of the 3, using declarative criteria to filter results based on context, user, or other structured data associated with the text in question.   
The more relevant metadata you can assign to a text, the better the search results will be. Graph would be one, but also simpler info would work.  
  
**Keyword search**  has been the standard search technique for decades; searches for words in common with the prompt.    
  
  <img width="350" height="180" alt="image" src="https://github.com/user-attachments/assets/de7409db-737e-4fe5-870b-6fb1a92045fc" />   
  
It counts the frequency of each prompt word in each document and gives a reward to the words which are frequent in a document AND less frequent included in the knowledge base. 
More in detail:  
  - each document in the knowledge base, as well as the prompt, are treated like a **bag of words**, which is a word frequency vector; for each word in each document there is a column showing how many times this word appears in the document or in the prompt. This is called **TF = term frequency**
  - a table is generated where each row is a word, and each column is a document, so that all words in all documents are included  
  - in order to penalize longer documents, which by nature are more lokely to contain a word, we divide the count of word occurrences by the total words in the document (**keyword density** is fine, since hopefully we don't have to deal with keyword spamming from creators who want to come higher in search results!)
  - this table is created before any query as taken place  
  
  <img width="540" height="365" alt="image" src="https://github.com/user-attachments/assets/e4503080-59b4-435b-a592-94248c17c650" />  
  
  - this table also includes a column showing the % of documents in the knowledge base, that contain that word. We flip this, to give more weigth to the rare words ("pizza"), in comparison to frequent words ("the", "get", etc.); we smooth this otherwise excessive reward, it by applying a log; this is called **IDF = inverse document frequency**  
  
  <img width="708" height="376" alt="image" src="https://github.com/user-attachments/assets/17a52739-ebd6-4e90-a2f3-d8d8f02ef333" />  
  
  - when a prompt is given, a bag of words is created from it and joined to the previous table
  - each document is ranked based on the method above  

This technique has evolved from **TF-IDF** to **BM25** (best-matching 25), where BM25 introduced 2 knobs to smoothen:  
  - the reward for keyword density (1.2-->max smooth to 2-->default) 
  - the penalization for longer documents  
  
<img width="695" height="313" alt="image" src="https://github.com/user-attachments/assets/ca78287f-d5fe-4927-a6c7-292f28e8e5e2" />  

BM25 has been the most commonly used method for decades now. It is relatively simple, and works well especially when users use precise terminology in their queries, such as product codes or names. When this is not the case, we can use semantic search.  

**Semantic search** uses embedding to find similarities in meaning.  
Embedding means translating a single word, a sentence, a chunk, or an entire document, into multi-dimensional vector, to then calculate the distance between the prompt and the desired text. This is easy to visualize in 2-dimensions, where you can use the distance between 2 points, as seen in geometry.  
  
<img width="334" height="242" alt="image" src="https://github.com/user-attachments/assets/682b837c-cb5d-42c0-8a49-0904fd663abc" />  
  
In multi-dimensional space (typically 100s to 1000s), the 2 methods to measure the distance are:
  - Cosine similarity (compares directions of vectors)  
  - DOT product (compares direction and length of vectors)  
  
<img width="634" height="267" alt="image" src="https://github.com/user-attachments/assets/957d027c-797d-4c0c-88ac-9880363d294d" />   
  
The process relies on the embedding, which is trained specifically for this task, and is not, as one might think, based on the LLM training:  
  - First, the model is initializes with millions of pieces of text; the model assigns to each of them a random vector location  
  - Then, each text is shown to the model in pair with another of those texts, and these pairs are labeled as "positive" (similar) or "negative" (not-similar); as the model proceeds, it edits the random multi-dimensional locations to reflect these distances, i.e. moving positive pairs closer and negative pairs further away. This is repeated a few times until the performance is optimal  
  - Note how semantic vectors are essentially random, do not have specific meaning; if you train the vector a second time, it will assign totally different vectors to the same texts  
  
Open source and API embeddings exist, so you don't need to even fine-tune them; however, it's good to know how they work, so you can use them properly and understand their mechanism and limitations.  

Typically, a retriever uses all 3 approaces described above:  

<img width="700" height="300" alt="image" src="https://github.com/user-attachments/assets/32c62cbc-5b41-4d38-a744-01724a9a1350" />  
  
  - You get 2 lists of results from keyword search and semantic search
  - Metadata filter removes some of them
  - Then, the remaining results are combined using a technique called **reciprocal rank fusion (RRP)**

RRP scores documents from the 2 lists based on 2 knobs:
1. Reward for being highly ranked in a list; "k" smooths this reward  
2. Weight between semantic and keyword (current default is 0.7 semantic)  
  
<img width="748" height="292" alt="image" src="https://github.com/user-attachments/assets/5014a1e4-e178-46e8-a93a-1bb6e975ed90" />  
  
<img width="700" height="300" alt="image" src="https://github.com/user-attachments/assets/41f43457-88e2-420b-aea6-8c6d9ce06a9c" />  

### Evals  
We've seen that there are several knobs to optimize the model:
- how many top k results do I add to the prompt (typically 5-15)?
- the 2 knobs from BM25
- the RRP knobs when I merge semantic with keyword search

How can I move all the knobs described above, and be sure that I'm improving search results?  
I need to build a set of prompts (10, 100, 1000, something that can be achieved with the resources available) and the relevant documents that I expect to be retrieved. This is the source of truth that I can use to measure the performance of my retriever, while I move the knobs.  

Metrics:
- **recall@k**: % of relevant documents that are actually added to the prompt; for large text corpuses, it will stay low by definition, since you only return 10 results. 
- **precision@k**: % of documents included in the prompt, which are actually relevant
- **MAP@k = mean average precision at k**: average of precision@k, between 1 and k (see picture below)
- **MRR@k** = mean reciprocal rank, shows you the rank of the first relevant document produced; 1 means the highest ranked document is always relevant, lower than 1 is probably a bad smell  
  
<img width="742" height="360" alt="image" src="https://github.com/user-attachments/assets/b621eaf6-f742-4ed0-9572-0e672ef100a3" />  
  
<img width="734" height="377" alt="image" src="https://github.com/user-attachments/assets/3ab25a92-5b94-4344-93ad-48051a5c6885" />  
  
### Putting it in Production  
With 1000-dimentional embeddings and 500 words per page AND 500 words per chunk, Semantic search can be done:  
- In Numpy, until knowledge bases of 20k pages = 20k chunks  
- in pgvector (extension of PosgreSQL) until 200k pages = 200k chunks  
- Dedicated vector database above that, or whenever search is slow for the user (i.e. 200+ ms)  
The reason is that numpy and relational databases use KNN algotythm for vector search; this algorythm compares the vector of the prompt with each chink in the knowledge mase, ranks them ansd returns the top k. This is the best way to do it, but it scales linearly with chunks, which can become an issue with scale.  
Vector databases use more efficient algorythms that scale logarythmically, speeding up document search at scale. they follow a heuristic approach, i.e. not finding the absolute best match, but a local optimum, which works well with millions+ of chinks, but less well for company policies.  
- ANN = approximate nearest neighbour, in particular an algo called NSW = navigable small world; it creates a proximity graph among vectors in the knowledge base which are close to each other, i.e. the 3-5 closest. then the prompt vector is compared with a random vector and then compared with the neighbours, looking for a closer match; it stops when no neighbour is closer.   
- HNSW is similar, but even more aggressive, creating a 1% and 10% samples of the nodes, navigating the 1% sample same as above to find a local optimum, then moving to the 10% sample, repeating, then to the full size.  

In this course, we will use [Weaviate](https://weaviate.io/), an open-source vector database; you can use any other, which provides similar features.  
Note that the vector database does not normally include the embedding model.  
However, it does provide tools not only for semantic search, but also for keyword search and hybrid search.  

### Chunking  
If you need to vectorize a book, it would be difficult to compress it to one single meaning; splitting it into sentences or paragraphs would be probably better.  
Moreover, embedding models have currently narrow limitations and can only embed a few hundred words at a time. The LLM also has a million tokens context window, so it needs smaller citations from inside the book, in the same way that a person would look up one page of the book.  
Chunking allows to isolate parts of text which are small enough to be read by the user, and large enough to give enough context.  
The simplest way is to use a fixed-size (250-500 characters) chunking strategy, with a 10-20% overlap. The length also depends on the prompt, i.e. history of Git works better with longer chinks, while "how do I commit?" works better with a shorter text.    
Fixed-size chunking can be set on characters, words, or tokens.  
Another method would be to split on new line, or dot, or other context separators (i.e. <p> for HTML documents); this method is called **recursive character text splitting**; one limitation is that titles get separated from their own text, so this gets normally corrected.  
    
<img width="687" height="244" alt="image" src="https://github.com/user-attachments/assets/f6d8c75f-e861-4ee3-bcbe-4a9abd8194cb" />  
  
Normally these 2 methods are combined, i.e. split chapters, split paragraphs, but then split each long paragraph using fixed-size.     
Or different sizes of fixed-size plus different character splits, until you reach the best performance in evals.  
Chunks can inherit metadata from their source document, including the specific location of the chunk within the document, but also chapter name, file name, chunk number, etc.    
These metadata can also be used to improve the search results, i.e. in the example in the course, the prompt asks "history of Git", from this [book](https://git-scm.com/book/en/v2). As you can see, there's a whole sub-chapter (1.2 [A Short History of Git](https://git-scm.com/book/en/v2/Getting-Started-A-Short-History-of-Git)) which should be the one to be used for the response. This shows you how metadata filtering can dramatically improve retrieval quality, while also speeding up the search by limiting the chunks to be searched.  

So far chunking is somehow deterministic; this can split text in a way that destroys meaning, as in this example:  
  
<img width="463" height="144" alt="image" src="https://github.com/user-attachments/assets/56de03a5-8743-4fe0-9bde-b625d819952c" />  
  
More computationally expensive techniques can cover such cases:
- **semantic chunking**: each sentence is vectorized and compared with the following sentence; if they are different over a defined threshold, the chunk is cut there. This dramatically improves precision and recall. Expensive computationally and also to maintain.   
- **LLM chunking**: an LLM is a master in such cases, but costs a lot (as of 2026) to make it go through entire text collections. it can chunk based on meaning, similar to semantic chunking. Expensive computationally and also to maintain.
- **Context-aware chunking**: an LLM can also add metadata/context to each chunk, such as a short title; this is cheaper and can go on top of any other chunking method, recommended as a first improvement over fixed-size or character splitting.
  
<img width="712" height="188" alt="image" src="https://github.com/user-attachments/assets/e5653b4b-2843-4f1c-b370-16597c7be57b" />  
  
<img width="751" height="415" alt="image" src="https://github.com/user-attachments/assets/b73b2bc7-1b95-4d3f-903e-36b30181ab21" />  
  
Which one to use?
Trade-off will guide you to the best decision for your use case. Start with simple approaches, and evaluate upgrading if costs and benefits make sense.

 
 ### Query (=prompt) re-writing  
This is possibly the single biggest improvement in your retrieval performance, also mentioned by Databricks as a key driver for performance improvement.  
Having an LLM re-write the user prompt, to align with the contents of the RAG, helps greatly  
  
<img width="744" height="378" alt="image" src="https://github.com/user-attachments/assets/8b56b34c-1074-4107-bdba-4c35f1f7346a" />  
  
<img width="736" height="385" alt="image" src="https://github.com/user-attachments/assets/a01ecefe-7570-4dde-91e7-c7830f01a5ea" />  
  
Other, more sophisticated methods to improve the user prompt:
- Named entity recognition: flags people names, locations, dates, etc.
- Hypothetical document embeddings (HyDE): created a hypothetical, perfect quality search result, based on the type of documents in your RAG
 

The current design, as of 2026, is that every chunk of every document in the knowledge base, before any prompt is given by the user, is encoded with one-time or with daily batch processes, into a vector that somehow captures the meaning of the chunk, compressing it into a vector of 100-1000 numbers, instead of 100 words. When the user submits a prompt, the same is done with the prompt, and the 2 vectors are then compared; the top 10 chunks that are closest to the user prompt, are returned and added to the user prompt. This method is called **bi-encoder**  
However, there are other possible architectures which provide better quality but are much much slower:  
- **Cross-encoder**: concatenates the prompt with each document and a relevance score is calculated. It almost always performs better than bi-encoder, but encodes each document at the moment of user prompt, making wait times pretty long, minutes maybe.  
- **LMM re-ranking**: even more expensive than cross-encoder, performs similar results, so as of 2026 not economically sensible.
- **ColBERT** (Contextualized late interaction over BERT): provider quality almost at the level of cross-encoding, at decent speed; the major cost is 10x more vector storage; used in legal and medical fields where accuracy is extremely important. Like bi-encoder, documents are embedded beforehand, not in chunks, but at token level, like in LLMs; the same for the prompt. the tokens are then put into a matrix and for each row of the matrix (i.e. for each token in the prompt), the distance is calculated with each token of the document; the document token with the closest distance is identified and its distance summed up with all other closest distances between other tokens in the prompt and the tokens in the document. the sum gives a MaxSim; the documents with the best MaxSim are the relevant ones.  

  
<img width="910" height="441" alt="image" src="https://github.com/user-attachments/assets/bf190a93-7be0-429c-95a1-6b487c37af67" />  
  

### Re-ranking
Re-ranking is done after retrieval, and the results are re-ranked using a more expensive method. 
The above methods are very expensive, but can be easily used for the final re-ranking, i.e. after the text and semantic searched have produced a list of relevant documents, narrow down this list using a cross-encoder. Vector databases offer this as a standard feature, very easy to implement.  
So essentially, the initial retrieval is kept a bit broader, to capture more relevant results, and then the re-ranking cuts the non-relevant results and only keep the really relevant ones.  
  
<img width="916" height="362" alt="image" src="https://github.com/user-attachments/assets/1a21aae3-597c-420d-a1f1-4e47f982c572" />  
    
<img width="460" height="241" alt="image" src="https://github.com/user-attachments/assets/dbdefd91-511e-4339-87d2-dc072b119d1f" />  
  
<img width="250" height="236" alt="image" src="https://github.com/user-attachments/assets/72e0bdde-ab57-4be6-a18d-1b6e8a8e4d8b" />  
  

### LLM and using the retrieved data  
The LLM understand text at a much deeper level than a bi-encoder retriever.   
The semantic search described above assigns one vector to a chunk of text, say, 100 words. It loses a lot of context and nuances. 
The LLM:  
- assigns a static vector to each token, also called first guess, like the average meaning of each token, i.e. "dog" can be animal or hot-dog or rapper, etc.   
- then applies **Attention** to see, for each token, which other tokens in the (prompt, chunk, etc) are relevant to contextualize it  
- then applies **feed-forward**, to edit the vector and create a totally new and unique one, which has a refined meaning of "dog" within the particular context in this prompt or chunk.  
- it repeats this process, called **transformer** block or transformer layer, 10-100 times, until the vector perfectly explains the meaning of dog in that text, what it's doing, where it is, etc.  
   
As you can see, the vector is much more precise than the one used in the retriever.  
While using transformers might be 100x more expensive than using a retriever for a RAG, it seems quite obvious that this is, long term, the best way to move forward; give the LLM a document, and let the LLM do it's thing with it: analyse it, chunk it, embed it using transformers; then, when the user comes with a prompt, embed it also with transformers, and then compare the vectors. This would be the ultimate internal search engine. Maybe a pragmatic way would be to mix those, i.e. have a system that embeds the most frequently searched documents using transformers, and the long tail without.   
  
You k ow the the generative work of the LLM is to randomly choose tokens based on a probability distribution.  
You have some knobs that allow you to influence this:
- Temperature: makes the choice more deterministic (i.e. always pick the highest probability) or more creative  
- Top-k or Top-P: choose the top k results, or the most likely until you get to 80-90 percentiles, i.e. no long tail
- Repetition penalties, to avoid
- Logit biases: penalize in promote specific words (i.e. less bad words, more category names for classification)


  
<img width="758" height="402" alt="image" src="https://github.com/user-attachments/assets/62492e43-0548-4212-bdbb-b9d3a70bd322" />  
   
<img width="696" height="260" alt="image" src="https://github.com/user-attachments/assets/2e53bafe-1f36-446c-9572-a041a1892080" />  
  
### Choosing the right LLM  
When choosing an assistant for our work, we tend to simply pick the best, latest model available: the benefit usually justifies its cost, which is typically covered by the 20 EUR/month plan (as of 2026).  
Instead, when we build a software product, this that can massively scale the number of requests to the LLM, and go well beyond the 20/month. In these cases, a cost-benefit analysis helps save a lot of money, essentially by choosing, for each step, a cheaper LLM model, that is just as good as the task that it needs to do for that specific step. Eventually, a more capable model will then check the results and maybe fix some errors.  
  
How can you choose the right one?  
- Model size (number of parameters: as of 2026, frontier models have 1 trillion parameters)  
- Latency (bigger models are slower)  
- Cost  
- Relevant benchmarks  
  - you want one that is not already easy for the LLMs you are evaluating, and that is specific to the you need it for   
  3 kinds if benchmarks:  
  - Automatic (i.e. MMLU): lists of tasks and expected results, i.e. math problems, programming, general knowledge, etc. Find one that is close to your problem.  
  - Human-evaluated (i.e. LLM Arena): humans are given 2 responses and asked which option they prefer. Captures nuances better than automatic tests.  
  - LMM-as-a-judge: an LLM rates another LLM's responses; good and cheap; caveat: they prefer answers from their own family of models.  
  
LLMs are evolving rapidly, so be ready to swap your LLM with a newer/better/cheaper one.  

### Prompt engineering  
- Use a structured synthax such as OpenAI's messages format, a json format.  
  
<img width="362" height="379" alt="Screenshot 2026-07-25 at 21 02 19" src="https://github.com/user-attachments/assets/9271d38d-4f62-4de1-9f34-8545f6885e1c" />  
  
Roles can be system, user, or assistant:   
- User and assistant pile up as the conversation progresses, i.e. the next prompt includes the system prompt and the previous conversation between the user and the LLM.  
- System comes at the beginning of each prompt, and gives a set us useful instructions, such as current date, cut-off date, processes to follow, the personality and response style. Check out Anthropic's [system prompts](https://platform.claude.com/docs/en/release-notes/system-prompts) for each LLM model  
- You can create your own system prompt for the RAG, i.e. by indicating the following:
  - Use only retrieved documents to answer prompts
  - Judge whether a document is relevant
  - Cite sources in responses

Create a **prompt template** that will define the structure of the prompt and where/how RAG content will be injected:  
For example, you start with the system prompt, followed by the chat history, then the top 5 results from the retriever, and finally the latest user prompt that the LLM should respond to  
  
<img width="716" height="303" alt="Screenshot 2026-07-25 at 21 14 43" src="https://github.com/user-attachments/assets/4277cc9b-0d79-44ba-8157-c4b36e13ad72" />  
  
Other methods for smaller models (fronier models have it by default):
- In-context learning: you inject examples of questions and desired answers, similar to fine-tuning the model; this cal scaled i.e. if successful answers are stored in the vector database    
- Encourage reasoning: you allow the model to use some tokens to reason before giving the answer (**reasoning model**); Similarly, **chain-of-thought** tells the LLM to first plan, then execute each step of the plan  
  - Some providers give access to the reasoning part, useful for debugging, others don't  
  - Reasoning adds latency and is more expensive, but quality of responses of course increases  
  
**Context window management** grows quickly, so prune context in your design:  
- RAG results of previous answers  
- reasoning tokens of previous answers  
- keep the last 5-10 turns in the chat, or have a separate LLM summarize older questions and answers   

**Hallucinations** are impossible to fully avoid even in RAGs, simply because LLMs are probabilistic models. However, there are methods to minimize them:  
- In the system prompt, require the LLM to only ground its responses on the retrieved information  
- Citing sources can help you double-check hallucinations, but this is also a difficult task for an LLM  
- One solution can be to use another LLM or tool (i.e. ContextCite) to check the citation and verify if this is actually correct, or add a step to the pipeline, where the LLM itself calls the cites chunk and verifies that it is correct.  
  
The first and last step when working with the LLM part of a RAG is to evaluate its performance. The LLM needs to:  
- check the responses from the retriever, ideally remove some irrelevant ones  
- respond clearly, incorporating the relevant informatio and citing sources  
- the open source library **ragas** provides some help  

### Agentic RAGs 
As anticipated, you want to use different LLMs to perform one specific task each; this saves you money and can produce fast responses with low latency.  
One way is to **fine-tune small models** to produce such specialized behavior; fine-tuning does not teach the LLM new knowledge, but changes it's behavior and the way it responds, i.e. can generate yes/no outputs, use specific terms, etc. Learning to fine-tune models requires a recommended separate course. Otherwise, many fine-tuned models are also available on Hugging Face and elsewhere.    
  
<img width="760" height="390" alt="Screenshot 2026-07-25 at 23 38 50" src="https://github.com/user-attachments/assets/89ae2eda-fb04-4641-8e12-6895a34fd1c5" />  
  


### Moving your RAG to PROD

Production poses different challenges than prototyping:   
- Scaling with more traffic: more users can highlight unexpected issues and bottlenecks, increasing latency and load, and costs
- Unpredicted prompts, with system struggling with those, potentially providing wrong or un-desired answers  
- Security and privacy: malicious actors can try to exploit your system to give information, get free stuff, or understand your code to copy your business  
- Real world data is often messy  
  
<img width="440" height="352" alt="Screenshot 2026-07-26 at 10 35 52" src="https://github.com/user-attachments/assets/8a336f0a-3683-4eb3-88c1-08208c1e9270" />  
  
A robust observability system helps you deal with most of these. These metrics typically include:  
- Standard software performance metrics: latency, throughput, memory and CPU usage
- Quality metrics: user satisfaction and system output quality, such as:
  - Context Precision
  - Chunks retrieved (ideally around 5)
  - Answer relevance
  - Faithfulness (given the text retrieved, how faithful the LLM is to those)
- Typically grouped averages, but also detailed logs, to dive deeper
- In case of professional products, AB testing would also help
- System-level (to see what is problems you might have) vs. component level (to dive deeper to which component is causing it) 

Software metrics can be collected cheaply, code-based; quality typically is more expensive to collect, and typically includes human-based (very expensive) and LLM-based (moderately expensive).  
  
<img width="890" height="415" alt="Screenshot 2026-07-26 at 11 31 46" src="https://github.com/user-attachments/assets/42259a72-c2db-45ce-a646-48ac11ace019" />  
  
<img width="888" height="417" alt="Screenshot 2026-07-26 at 11 34 17" src="https://github.com/user-attachments/assets/aeb1cad0-1b23-4615-9095-655defdf43d1" />  
  
Typical tools for code-based monitoring include:
- Datadog and Grafana, for typical measures such CPU and memory usage
- Phoenix (by Arize) to track details of the entire RAG process; it's integrated with RAGAS and can therefore measure some quality metrics as well, including the ability to test your own prompts and see how they perform. It can also AB test changes to your system.
  
<img width="85" height="93" alt="Screenshot 2026-07-26 at 12 39 55" src="https://github.com/user-attachments/assets/3ab8fbdf-2e9e-4227-8123-327d6754f7e3" />  
  
<img width="856" height="451" alt="Screenshot 2026-07-26 at 12 38 18" src="https://github.com/user-attachments/assets/d697dae3-ca38-4026-90fa-db3d389e6309" />  
    
<img width="858" height="257" alt="Screenshot 2026-07-26 at 12 35 48" src="https://github.com/user-attachments/assets/00c0344a-b187-4da7-9d86-25abd383a42f" />
  
A crucial step to create good evals, is to keep memory of prompts and responses as they are submitted to the system, to have a baseline that you can compare to when making changes to your RAG.  
In Trace, you want to track the prompt and the answer, but also additional details.  
  
**You are optimizing trade-offs between cost, speed and quality.**
  
**Quantization** allows to compress LLMs and vectors generated by embedding models.  
LLMs typically use 16-bit = 2 byte vectors per parameter.  
With 1 trillion parameters, this means 2TB that goes in the GPUs VRAM, and a lot of data that needs to move from VRAM to GPU, which is the real bottleneck.  
For a RAG, a basic vector with 768 dimensions, at 32 bit = 4 byte per dimension, makes 3KB per vector = per chunk that need to go to RAM.  
Compressing these vectors by half or even 75% saves you half/75% RAM, is much faster, and quality decreases only marginally. Compressing more typically starts giving trade-offs with quality.  Many LLM models offer the 8 or 4-bit version.

**Costs** can be contained as follows:
- use smaller models (i.e. fewer parameters or quantized larger ones), eventually fine-tuning it for the task
- limit input and output tokens, i.e. reduce the top-k documents, encourage shorter answers or set a token limit
- cloud CPU can be limited at scale with dedicated cloud hardware
- cloud storage should be the (cheap) object storage for the RAG, HNSW should be in RAM

**Latency** is arbitrary and depends on the use case, i.e. ecommerce or trading must be fast, medical or legal advice can be slow.  
Latency is mostly driven by the LLM part (including re-ranking and query-rewriting), while the RAG is typically fast:
- use smaller models (i.e. fewer parameters or quantized larger ones), eventually fine-tuning it for the task  
- use an LLM router, that decides, based on the prompt, if the a large or smaller LLM is needed
- if the RAG is the issue, quantize its vectors, or shard the vector database

**Security**:  
The biggest security priority is typically to protect the data in the RAG. Having more confidential information on a separate tenant = cloud instance helps reduce the risk.  Also, hosting the LLM and vector database on premises helps reduce the risk.  
Encription is difficult with vector databases, but field is evolving.  
  
**Multi-modal** RAG + LLM allow to search text AND images. It converts the image to a vector based on its meaning, and retrieves it based on similarity search as with text. The image gets added to the augmented LLM prompt. The LLM tokenizes the image, essentially by splitting it into smaller regions and tokenizing each region with 100-1000 tokens each, depending on the number of pixels.
The current research is trying to skip the conversion to text and essentially converting PDF files and PowerPoint directly into images to then be embedded or tokenised. However, images are very information-dense and it is challenging at the moment to process.
Attempts to parse PDFs are not successful yet, so the best approach is to extract all text with tools, and then for pages with images, the state-of-the-art is to treat the whole page like an image, i.e. split it into, say, 100-1000 sections and embed each section, then do the searching using a method similar to ColBERT, i.e. summing up the similarity of each section in the page with the prompt.   

