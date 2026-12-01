import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.evaluation.evaluate_ragas import prepare_samples


class RagasInputsTest(unittest.TestCase):
    def test_legacy_references_match_question_id_and_text(self):
        with TemporaryDirectory() as directory:
            questions = Path(directory) / 'questions.json'
            questions.write_text(json.dumps([
                {'id': '1', 'question': 'Qual é a função da ONU?', 'resposta_ideal': 'Terminar a rede óptica.'},
                {'id': '2', 'question': 'Outra pergunta?', 'resposta_ideal': 'Outra resposta.'},
            ]), encoding='utf-8')
            row = {
                'question_id': 1, 'question': 'Qual é a função da ONU?',
                'answer_raw': 'Terminar a rede óptica. [1]',
                'answer': 'Terminar a rede óptica. [1]\n\nFontes:\n[1] Manual.',
                'evidence': [{'text': 'A ONU termina a rede óptica.'}],
            }
            correct, different = prepare_samples([
                row,
                dict(row, question='Uma pergunta de outro conjunto?', evidence=[]),
            ], [questions])

        self.assertEqual(correct['reference'], 'Terminar a rede óptica.')
        self.assertEqual(correct['response'], row['answer_raw'])
        self.assertEqual(correct['retrieved_contexts'], ['A ONU termina a rede óptica.'])
        self.assertEqual(correct['skipped'], {})
        self.assertIsNone(different['reference'])
        self.assertEqual(different['skipped']['factual_correctness'], ['missing_reference'])
        self.assertEqual(different['skipped']['faithfulness'], ['no_retrieved_context'])

    def test_no_rag_answer_with_embedded_reference_can_be_scored(self):
        sample, = prepare_samples([{
            'question': 'Qual é a função da ONU?',
            'answer': 'Terminar a rede óptica.',
            'gold': {'resposta_ideal': 'Terminar a rede óptica.'},
            'config': {'rag': False},
        }], [])
        self.assertEqual(sample['skipped'], {
            'faithfulness': ['no_retrieved_context'],
            'context_recall': ['no_retrieved_context'],
        })

    def test_question_csv_overrides_embedded_reference_and_preserves_claim_lines(self):
        with TemporaryDirectory() as directory:
            questions = Path(directory) / 'questions.csv'
            questions.write_text(
                'id,question,resposta_ideal\n'
                '1,Qual é a função da ONU?,"A ONU termina a rede óptica.\n'
                'A ONU entrega a conexão por Ethernet."\n',
                encoding='utf-8-sig',
            )
            sample, = prepare_samples([{
                'question_id': '1',
                'question': 'Qual é a função da ONU?',
                'answer': 'Ela termina o enlace óptico.',
                'gold': {'resposta_ideal': 'Referência antiga.'},
            }], [questions])

        self.assertEqual(sample['reference'].splitlines(), [
            'A ONU termina a rede óptica.',
            'A ONU entrega a conexão por Ethernet.',
        ])
