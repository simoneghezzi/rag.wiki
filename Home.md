Welcome to the rag wiki!

## Retrieval Augmented Generation (RAG) by Zain Hasan - Deeplearning.ai

Retrieval augmented generation means that an LLM gets help by a retriever, that queries a knowledge base, to answer a prompt, and the retriever adds this information to the prompt, together with the user prompt, to augment the LLM generating the response.  
The information is typically a summary of the chunks found, although it could probably be set to just mention the original texts.  
The idea is to give the LLM access to information that the LLM was not trained on, i.e. private documents or a code base.  
The response is more grounded, up to date, and can cite sources, allowing the user to check them.  
  
<img width="762" height="343" alt="image" src="https://github.com/user-attachments/assets/79fefcd8-018b-4695-91b5-6fdb863b6a54" />
  
<img width="762" height="130" alt="image" src="https://github.com/user-attachments/assets/d9b36d36-3108-49e8-9926-be2c4dde7c14" />

The retriever is essentially a simple search engine: when you give it a prompt, the retriever ranks documents that are most relevant to the prompt and adds the full content of such documents to the prompt, typically in a json format, i.e. including metadata such as date, title, text, author, etc.  
Like with current search engines, this mechanism needs manual fine tuning at the moment.  
Also note that we are working with clean data already, i.e. documents are nicely stored as json. Real life requires steps to convert i.e. pdf documents to this format.     
Typically, vector databases are used for fast retrieval, but it seems that relational databases could also be used, or will soon converge to offer that kind of service, similar to what Posgres, Snowflake and Databricks do.  

### How retrieval works  
At high level, the retriever has access to a knowledge base, which is essentially a bunch of text files.  
It uses 3 complementary techniques to find the most relevant documents:    
  - Keyword search (exact words)  
    - TF-IDF (original approach) --> BM25 (refined approach)  
  - Semantic search (overall meaning)  
  - Metadata filtering (date, user profile, user location, IAM, graph charts, etc.) to narrow down results from the previous two methods   
    - Page Rank belongs to this category: it has nothing to do with the actual content, but ranks pages based on how popular they are   
  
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
  

  









 
