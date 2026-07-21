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
    - TF-IDF (original approach)  
    - BM25 (refined approach)  
  - Semantic search (overall meaning)  
  - Metadata filtering (date, user profile, user location, IAM, graph charts, etc.) to narrow down results from the previous two methods   
    - Page Rank belongs to this category: it has nothing to do with the actual content, but ranks pages based on how popular they are   
  
Each has pros and cons, and their use in combination improves performance.  
  
<img width="490" height="428" alt="image" src="https://github.com/user-attachments/assets/d4751fe8-be6e-4960-b355-ed08cb66ded1" />
**Metadata filtering** is the easiest of the 3, using declarative criteria to filter results based on context, user, or other structured data associated with the text in question.   
The more relevant metadata you can assign to a text, the better the search results will be. Graph would be one, but also simpler info would work.  
  
**Keyword search**  has been the standard search technique for decades; searches for words in common with the prompt.    
  
  <img width="727" height="346" alt="image" src="https://github.com/user-attachments/assets/de7409db-737e-4fe5-870b-6fb1a92045fc" />   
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







 
