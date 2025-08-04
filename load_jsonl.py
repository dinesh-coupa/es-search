import json

from pprint import pprint
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer

class VectorDB:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.es = Elasticsearch('http://localhost:9200')
        client_info = self.es.info()
        print('Connected to Elasticsearch!')
        # pprint(client_info.body)
        self.index_name = 'scdp_kb_v1'

    def create_index(self):
        self.es.indices.delete(index=self.index_name, ignore_unavailable=True)
        # self.es.indices.create(index=self.index_name)
        self.es.indices.create(index=self.index_name, mappings={
            'properties': {
                'embedding': {
                    'type': 'dense_vector',
                }
            }
        })

    def get_embedding(self, text):
        return self.model.encode(text)

    def insert_documents(self, documents):
        operations = []
        for document in documents:
            operations.append({'index': {'_index': self.index_name}})
            # operations.append(document)
            operations.append({
                **document,
                'embedding': self.get_embedding(document['Question']),
            })
            print(operations)
        return self.es.bulk(operations=operations)
    
    def reindex(self, jsonl_path):
        self.create_index()
        with open(jsonl_path, 'rt') as f:
            documents = [json.loads(line) for line in f]
            print(documents)
        return self.insert_documents(documents)
    
    def search(self, query):
        knn={
            'field': 'embedding',
            'query_vector': self.get_embedding(query),
            'num_candidates': 50,
            'k': 10,
        }
        size=5
        return self.es.search(index=self.index_name, knn=knn, size=size)
    

if __name__ == "__main__":
    jsonl_path = 'jsonl.jsonl'
    vdb = VectorDB()
    # print(vdb.reindex(jsonl_path))
    print(vdb.search("what is the meaning of DDM ?"))



