from roteiro2video.scenes import split_into_scenes

ROTEIRO = """
A floresta amazonica e o maior bioma tropical do planeta. Ela abriga milhoes
de especies de plantas, animais, fungos e microorganismos, muitos ainda nao
catalogados pela ciencia. Rios gigantescos cortam a regiao, levando agua e
nutrientes por milhares de quilometros.

Nos ultimos anos, o desmatamento tem avancado em ritmo preocupante. Diversas
organizacoes monitoram a floresta por satelite para identificar areas de
corte ilegal. A fiscalizacao, porem, enfrenta desafios logisticos enormes
devido ao tamanho da regiao.

Pesquisadores acreditam que a preservacao da floresta e essencial para o
equilibrio climatico global.
""".strip()


def test_scenes_within_target_duration():
    scenes = split_into_scenes(ROTEIRO, scene_seconds_min=5, scene_seconds_max=10)
    assert len(scenes) >= 2
    for scene in scenes:
        # pequena tolerancia: a ultima cena pode ficar levemente fora por causa
        # da fusao de cenas curtas no final.
        assert scene.estimated_seconds <= 11.5
        assert scene.narration_text.strip() != ""
        assert scene.image_prompt.strip() != ""


def test_scene_indices_are_sequential():
    scenes = split_into_scenes(ROTEIRO, scene_seconds_min=5, scene_seconds_max=10)
    assert [s.index for s in scenes] == list(range(len(scenes)))


def test_style_prefix_in_heuristic_prompt():
    scenes = split_into_scenes(
        ROTEIRO, scene_seconds_min=5, scene_seconds_max=10, style_prefix="cinematic, 4k"
    )
    assert all(s.image_prompt.startswith("cinematic, 4k") for s in scenes)


def test_long_single_sentence_is_split():
    long_sentence = "palavra " * 80 + "."
    scenes = split_into_scenes(long_sentence, scene_seconds_min=5, scene_seconds_max=10)
    assert len(scenes) >= 2
    for scene in scenes:
        assert scene.estimated_seconds <= 11.5


def test_invalid_min_max_raises():
    import pytest

    with pytest.raises(ValueError):
        split_into_scenes("texto", scene_seconds_min=10, scene_seconds_max=5)
