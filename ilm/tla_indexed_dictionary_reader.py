"""DictionaryReader with exact indexed lookup over the same model files."""

from time import perf_counter

from ilm.tla_dictionary_lookup import DictionaryLookup
from ilm.tla_dictionary_reader import DictionaryReader


class IndexedDictionaryReader(DictionaryReader):
    def __init__(self, baseline, entries):
        super().__init__(baseline, entries)
        start = perf_counter()
        self.lookup_index = DictionaryLookup.from_reader(self)
        self.index_build_seconds = perf_counter() - start

    def lookup(self, keys, train_distance):
        return self.lookup_index.lookup(keys, train_distance)
