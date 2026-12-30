#include "piper.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include "json.hpp"
#include "onnxruntime_cxx_api.h"
#include "uni_algo.h"
#include <thread>
#include <string_view>

#include <espeak-ng/speak_lib.h>

inline Ort::Env& get_ort_env() {
    static Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "piper"};
    return env;
}

namespace piper {

namespace {

constexpr int64_t STREAM_CONTEXT_FRAMES = 12;
constexpr int64_t STREAM_FIRST_CHUNK_FRAMES = 32;
constexpr int64_t STREAM_MIN_CHUNK_FRAMES = 24;
constexpr int64_t STREAM_MAX_CHUNK_FRAMES = 256;
constexpr double STREAM_BUFFER_SHARE = 0.5;

std::vector<Phoneme> utf8_to_codepoints(const std::string& s) {
    std::vector<Phoneme> codepoints;
    for (auto cp : una::views::utf8(s)) {
        codepoints.push_back(cp);
    }
    return codepoints;
}

// <dir>/<stem>.<part><ext> for <dir>/<stem><ext> (works for both .onnx and .ort)
std::filesystem::path split_model_path(const std::filesystem::path& model_path,
                                       const std::string_view part) {
    return model_path.parent_path() /
           (model_path.stem().string() + "." + std::string{part} + model_path.extension().string());
}

std::vector<float> tensor_as_floats(const Ort::Value& tensor) {
    const auto type_and_shape = tensor.GetTensorTypeAndShapeInfo();
    const auto count = static_cast<std::size_t>(type_and_shape.GetElementCount());
    std::vector<float> values(count);
    if (type_and_shape.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const auto* data = tensor.GetTensorData<Ort::Float16_t>();
        for (std::size_t i = 0; i < count; ++i) {
            values[i] = static_cast<float>(data[i]);
        }
    } else {
        const auto* data = tensor.GetTensorData<float>();
        std::copy(data, data + count, values.begin());
    }
    return values;
}

int64_t stream_next_chunk_frames(const Synthesizer::StreamState& state) {
    if (!state.started || state.seconds_per_frame <= 0.0) {
        return STREAM_FIRST_CHUNK_FRAMES;
    }

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - state.start_time).count();
    const double buffered = state.audio_seconds - elapsed;
    const double budget_frames = STREAM_BUFFER_SHARE * buffered / state.seconds_per_frame;

    return std::clamp<int64_t>(
        static_cast<int64_t>(budget_frames) - (2 * STREAM_CONTEXT_FRAMES),
        STREAM_MIN_CHUNK_FRAMES, STREAM_MAX_CHUNK_FRAMES);
}

} // namespace

using json = nlohmann::json;

std::unique_ptr<Synthesizer> Synthesizer::create(const std::string& model_path, const std::string& config_path, const std::string& espeak_data_path, std::optional<Ort::SessionOptions> options) {
    try {
    
    if (model_path.empty()) {
        return nullptr;
    }

    std::ifstream config_stream(config_path.empty() ? model_path + ".json" : config_path);
    auto config = json::parse(config_stream);

    if (espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, espeak_data_path.c_str(), 0) < 0) {
        return nullptr;
    }

    auto synth_ptr = std::make_unique<Synthesizer>();
    auto& synth = *synth_ptr;

    // Load config options
    if (config.contains("espeak")) {
        const auto &espeak_obj = config.at("espeak");
        if (espeak_obj.contains("voice")) {
            espeak_obj.at("voice").get_to(synth.espeak_voice);
        }
    }

    if (config.contains("audio")) {
        const auto &audio_obj = config.at("audio");
        if (audio_obj.contains("sample_rate")) {
            // Sample rate of generated audio in hertz
            audio_obj.at("sample_rate").get_to(synth.sample_rate);
        }
    }

    // phoneme to [id] maps
    // Single-codepoint phonemes go into phoneme_id_map (fast path);
    // multi-codepoint phonemes (e.g. diphthongs) go into multi_phoneme_id_map
    // so they cannot fold onto their first codepoint.
    if (config.contains("phoneme_id_map")) {
        const auto& phoneme_id_map_value = config.at("phoneme_id_map");
        for (const auto& from_phoneme_item : phoneme_id_map_value.items()) {
            auto codepoints = utf8_to_codepoints(from_phoneme_item.key());
            if (codepoints.empty()) continue;

            std::vector<PhonemeId> ids;
            for (const auto& to_id_value : from_phoneme_item.value()) {
                ids.emplace_back(to_id_value.get<PhonemeId>());
            }

            if (codepoints.size() == 1) {
                synth.phoneme_id_map[codepoints[0]] = std::move(ids);
            } else {
                synth.multi_phoneme_id_map[std::move(codepoints)] = std::move(ids);
            }
        }
    }

    if (config.contains("vowel_clusters") && config.at("vowel_clusters").is_array()) {
        for (const auto& cluster_val : config.at("vowel_clusters")) {
            if (!cluster_val.is_string()) continue;
            auto cluster = utf8_to_codepoints(cluster_val.get<std::string>());
            if (cluster.size() > 1) {
                synth.vowel_clusters.emplace_back(std::move(cluster));
            }
        }
    }

    synth.num_speakers = config.at("num_speakers").get<SpeakerId>();

    if (config.contains("inference")) {
        // Overrides default inference settings
        const auto& inference_value = config.at("inference");
        if (inference_value.contains("noise_scale")) {
            inference_value.at("noise_scale").get_to(synth.default_options.noise_scale);
        }

        if (inference_value.contains("length_scale")) {
            inference_value.at("length_scale").get_to(synth.default_options.length_scale);
        }

        if (inference_value.contains("noise_w")) {
            inference_value.at("noise_w").get_to(synth.default_options.noise_w_scale);
        }
    }

    synth.set_default_options();

    if (options) {
        synth.session_options = std::move(*options);
    } else {
        synth.session_options.DisableCpuMemArena();
        synth.session_options.DisableMemPattern();
        synth.session_options.DisableProfiling();
        synth.session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        synth.session_options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        synth.session_options.SetInterOpNumThreads(1);
        synth.session_options.SetIntraOpNumThreads((int)std::thread::hardware_concurrency());
    }

    const std::filesystem::path model_fs_path{model_path};
    const auto encoder_path = split_model_path(model_fs_path, "encoder");
    const auto decoder_path = split_model_path(model_fs_path, "decoder");

    std::error_code ec;
    if (std::filesystem::exists(encoder_path, ec) && !ec &&
        std::filesystem::exists(decoder_path, ec) && !ec) {
        // The full model is not needed when the split model is available
        synth.encoder_session = std::make_unique<Ort::Session>(
            get_ort_env(), encoder_path.c_str(), synth.session_options);
        synth.decoder_session = std::make_unique<Ort::Session>(
            get_ort_env(), decoder_path.c_str(), synth.session_options);
        synth.stream_z_type = synth.decoder_session->GetInputTypeInfo(0)
                                  .GetTensorTypeAndShapeInfo()
                                  .GetElementType();
    } else {
        synth.session = std::make_unique<Ort::Session>(
            get_ort_env(), model_path.c_str(), synth.session_options);
    }

    return synth_ptr;

    } catch (...) {
        return nullptr;
    }
}

Synthesizer::~Synthesizer() {
    espeak_Terminate();
}

bool Synthesizer::start(const std::string& text, phoneme_id_queue_t& phoneme_id_queue) {
    if (espeak_SetVoiceByName(espeak_voice.c_str()) != EE_OK) {
        return false;
    }

    // phonemize
    std::vector<std::string> sentence_phonemes{""};
    std::size_t current_idx = 0;
    const void *text_ptr = text.c_str();
    while (text_ptr != nullptr) {
        int terminator = 0;
        std::string_view terminator_str{""};

        const char* phonemes = espeak_TextToPhonemesWithTerminator(
            &text_ptr, espeakCHARS_AUTO, espeakPHONEMES_IPA, &terminator);

        if (phonemes) {
            sentence_phonemes[current_idx] += phonemes;
        }

        // Categorize terminator
        terminator &= 0x000FFFFF;

        if (terminator == CLAUSE_PERIOD) {
            terminator_str = ".";
        } else if (terminator == CLAUSE_QUESTION) {
            terminator_str = "?";
        } else if (terminator == CLAUSE_EXCLAMATION) {
            terminator_str = "!";
        } else if (terminator == CLAUSE_COMMA) {
            terminator_str = ", ";
        } else if (terminator == CLAUSE_COLON) {
            terminator_str = ": ";
        } else if (terminator == CLAUSE_SEMICOLON) {
            terminator_str = "; ";
        } else if ((terminator & CLAUSE_TYPE_SENTENCE) != CLAUSE_TYPE_SENTENCE) {
            // Not a sentence boundary, for example a dot that espeak-ng read as the
            // end of an abbreviation ("Mr.", "Dr."): keep the words apart
            terminator_str = " ";
        }

        sentence_phonemes[current_idx] += terminator_str;

        if ((terminator & CLAUSE_TYPE_SENTENCE) == CLAUSE_TYPE_SENTENCE) {
            sentence_phonemes.emplace_back();
            current_idx = sentence_phonemes.size() - 1;
        }
    }

    // phonemes to ids
    std::vector<Phoneme> sentence_codepoints;
    std::vector<PhonemeId> sentence_ids;
    phoneme_id_queue.reserve(sentence_phonemes.size());
    for (auto &phonemes_str : sentence_phonemes) {
        if (phonemes_str.empty()) {
            continue;
        }

        #ifdef LIBPIPER_FULL_AUDIOCHUNK
        sentence_codepoints.push_back(PHONEME_BOS);
        #endif
        sentence_ids.push_back(ID_BOS);

        #ifdef LIBPIPER_FULL_AUDIOCHUNK
        sentence_codepoints.push_back(PHONEME_BOS);
        #endif
        sentence_ids.push_back(ID_PAD);

        #ifdef LIBPIPER_FULL_AUDIOCHUNK
        sentence_codepoints.push_back(PHONEME_SEPARATOR);
        #endif

        auto phonemes_norm = una::norm::to_nfd_utf8(phonemes_str);

        auto emit_ids = [&](Phoneme phoneme, const std::vector<PhonemeId>& ids) {
            for (auto id : ids) {
                #ifdef LIBPIPER_FULL_AUDIOCHUNK
                sentence_codepoints.push_back(phoneme);
                #endif
                sentence_ids.push_back(id);

                #ifdef LIBPIPER_FULL_AUDIOCHUNK
                sentence_codepoints.push_back(phoneme);
                #endif
                sentence_ids.push_back(ID_PAD);

                #ifdef LIBPIPER_FULL_AUDIOCHUNK
                sentence_codepoints.push_back(PHONEME_SEPARATOR);
                #endif
            }
        };

        // Filter out (lang) switch (flags).
        // These surround words from languages other than the current voice.
        bool in_lang_flag = false;
        if (this->vowel_clusters.empty()) {
            auto phonemes_range = una::ranges::utf8_view{phonemes_norm};
            auto phonemes_iter = phonemes_range.begin();
            auto phonemes_end = phonemes_range.end();

            while (phonemes_iter != phonemes_end) {
                auto phoneme = *phonemes_iter;

                if (in_lang_flag) {
                    if (phoneme == U')') {
                        // End of (lang) switch
                        in_lang_flag = false;
                    }
                } else if (phoneme == U'(') {
                    // Start of (lang) switch
                    in_lang_flag = true;
                } else {
                    // Look up ids
                    auto ids_for_phoneme = this->phoneme_id_map.find(phoneme);
                    if (ids_for_phoneme != this->phoneme_id_map.end()) {
                        emit_ids(phoneme, ids_for_phoneme->second);
                    }
                }

                ++phonemes_iter;
            }
        } else {
            auto codepoints = utf8_to_codepoints(phonemes_norm);
            std::size_t i = 0;
            while (i < codepoints.size()) {
                auto phoneme = codepoints[i];

                if (in_lang_flag) {
                    if (phoneme == U')') {
                        in_lang_flag = false;
                    }
                    ++i;
                } else if (phoneme == U'(') {
                    in_lang_flag = true;
                    ++i;
                } else {
                    const std::vector<Phoneme>* matched_cluster = nullptr;
                    std::size_t token_len = 1;
                    for (const auto& cluster : this->vowel_clusters) {
                        if (cluster.size() > token_len &&
                            i + cluster.size() <= codepoints.size() &&
                            std::equal(cluster.begin(), cluster.end(),
                                       codepoints.begin() + static_cast<std::ptrdiff_t>(i))) {
                            matched_cluster = &cluster;
                            token_len = cluster.size();
                        }
                    }

                    if (matched_cluster != nullptr) {
                        auto ids_for_phoneme = this->multi_phoneme_id_map.find(*matched_cluster);
                        if (ids_for_phoneme != this->multi_phoneme_id_map.end()) {
                            emit_ids(phoneme, ids_for_phoneme->second);
                        }
                        i += token_len;
                    } else {
                        auto ids_for_phoneme = this->phoneme_id_map.find(phoneme);
                        if (ids_for_phoneme != this->phoneme_id_map.end()) {
                            emit_ids(phoneme, ids_for_phoneme->second);
                        }
                        ++i;
                    }
                }
            }
        }

        #ifdef LIBPIPER_FULL_AUDIOCHUNK
        sentence_codepoints.push_back(PHONEME_EOS);
        #endif
        sentence_ids.push_back(ID_EOS);
        #ifdef LIBPIPER_FULL_AUDIOCHUNK
        sentence_codepoints.push_back(PHONEME_SEPARATOR);
        #endif

        phoneme_id_queue.emplace_back(std::move(sentence_codepoints), std::move(sentence_ids));
        sentence_codepoints.clear();
        sentence_ids.clear();
    }

    return true;
}

bool Synthesizer::stream_encode_sentence(
    std::vector<PhonemeId>& next_ids,
    StreamState& state
    #ifdef LIBPIPER_FULL_AUDIOCHUNK
    , std::vector<int>& alignments
    #endif
) {
    auto memoryInfo = Ort::MemoryInfo::CreateCpu(
        OrtAllocatorType::OrtDeviceAllocator, OrtMemType::OrtMemTypeDefault);

    std::array<int64_t, 1> phoneme_id_lengths{static_cast<int64_t>(next_ids.size())};
    std::array<float, 3> scales{this->options.noise_scale, this->options.length_scale,
                                this->options.noise_w_scale};

    std::vector<Ort::Value> input_tensors;
    input_tensors.reserve((this->num_speakers > 1) ? 4 : 3);

    const std::array<int64_t, 2> phoneme_ids_shape{1, static_cast<int64_t>(next_ids.size())};
    input_tensors.emplace_back(Ort::Value::CreateTensor<int64_t>(
        memoryInfo, next_ids.data(), next_ids.size(), phoneme_ids_shape.data(),
        phoneme_ids_shape.size()));

    constexpr static std::array<int64_t, 1> phoneme_id_lengths_shape{1};
    input_tensors.emplace_back(Ort::Value::CreateTensor<int64_t>(
        memoryInfo, phoneme_id_lengths.data(), phoneme_id_lengths.size(),
        phoneme_id_lengths_shape.data(), phoneme_id_lengths_shape.size()));

    constexpr static std::array<int64_t, 1> scales_shape{3};
    input_tensors.emplace_back(Ort::Value::CreateTensor<float>(
        memoryInfo, scales.data(), scales.size(), scales_shape.data(),
        scales_shape.size()));

    std::array<int64_t, 1> speaker_id{static_cast<int64_t>(this->options.speaker_id)};
    constexpr static std::array<int64_t, 1> speaker_id_shape{1};
    if (this->num_speakers > 1) {
        input_tensors.emplace_back(Ort::Value::CreateTensor<int64_t>(
            memoryInfo, speaker_id.data(), speaker_id.size(),
            speaker_id_shape.data(), speaker_id_shape.size()));
    }

    static constexpr std::array<const char*, 4> input_names = {"input", "input_lengths",
                                                               "scales", "sid"};

    const auto output_names_strs = this->encoder_session->GetOutputNames();
    std::vector<const char*> output_names;
    output_names.reserve(output_names_strs.size());
    for (const auto& name : output_names_strs) {
        output_names.push_back(name.c_str());
    }

    auto output_tensors = this->encoder_session->Run(
        Ort::RunOptions{nullptr}, input_names.data(), input_tensors.data(),
        input_tensors.size(), output_names.data(), output_names.size());

    if (output_tensors.empty() || !output_tensors.front().IsTensor()) {
        return false;
    }

    const auto z_shape = output_tensors.front().GetTensorTypeAndShapeInfo().GetShape();
    state.z_channels = z_shape[1];
    state.z_frames = z_shape[2];
    state.z = tensor_as_floats(output_tensors.front());

    #ifdef LIBPIPER_FULL_AUDIOCHUNK
    if (output_tensors.size() > 1) {
        const auto alignments_shape = output_tensors[1].GetTensorTypeAndShapeInfo().GetShape();
        const auto num_alignments = static_cast<std::size_t>(alignments_shape[alignments_shape.size() - 1]);
        const auto alignments_values = tensor_as_floats(output_tensors[1]);

        alignments.resize(num_alignments);
        for (std::size_t i = 0; i < num_alignments; ++i) {
            alignments[i] = static_cast<int>(alignments_values[i] * static_cast<float>(this->hop_length));
        }
    }
    #endif

    return true;
}

bool Synthesizer::stream_decode_chunk(
    StreamState& state,
    const int64_t start_frame,
    int64_t& end_frame
) {
    const int64_t frames = state.z_frames;
    const int64_t end = std::min(frames, start_frame + stream_next_chunk_frames(state));
    const int64_t ctx_start = std::max<int64_t>(0, start_frame - STREAM_CONTEXT_FRAMES);
    const int64_t ctx_end = std::min(frames, end + STREAM_CONTEXT_FRAMES);
    const int64_t ctx_frames = ctx_end - ctx_start;

    std::vector<float> z_chunk(static_cast<std::size_t>(state.z_channels * ctx_frames));
    for (int64_t channel = 0; channel < state.z_channels; ++channel) {
        const auto* row = state.z.data() + (channel * frames);
        std::copy(row + ctx_start, row + ctx_end,
                  z_chunk.begin() + (channel * ctx_frames));
    }

    auto memoryInfo = Ort::MemoryInfo::CreateCpu(
        OrtAllocatorType::OrtDeviceAllocator, OrtMemType::OrtMemTypeDefault);

    std::vector<Ort::Value> input_tensors;
    input_tensors.reserve((this->num_speakers > 1) ? 2 : 1);

    const std::array<int64_t, 3> z_shape{1, state.z_channels, ctx_frames};
    std::vector<Ort::Float16_t> z_chunk_f16;
    if (this->stream_z_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        z_chunk_f16.resize(z_chunk.size());
        for (std::size_t i = 0; i < z_chunk.size(); ++i) {
            z_chunk_f16[i] = Ort::Float16_t(z_chunk[i]);
        }
        input_tensors.emplace_back(Ort::Value::CreateTensor<Ort::Float16_t>(
            memoryInfo, z_chunk_f16.data(), z_chunk_f16.size(), z_shape.data(),
            z_shape.size()));
    } else {
        input_tensors.emplace_back(Ort::Value::CreateTensor<float>(
            memoryInfo, z_chunk.data(), z_chunk.size(), z_shape.data(),
            z_shape.size()));
    }

    std::array<int64_t, 1> speaker_id{static_cast<int64_t>(this->options.speaker_id)};
    constexpr static std::array<int64_t, 1> speaker_id_shape{1};
    if (this->num_speakers > 1) {
        input_tensors.emplace_back(Ort::Value::CreateTensor<int64_t>(
            memoryInfo, speaker_id.data(), speaker_id.size(),
            speaker_id_shape.data(), speaker_id_shape.size()));
    }

    static constexpr std::array<const char*, 2> input_names = {"z", "sid"};
    const auto output_names_strs = this->decoder_session->GetOutputNames();
    const std::array<const char*, 1> output_names = {output_names_strs[0].c_str()};

    const auto decode_start = std::chrono::steady_clock::now();
    auto output_tensors = this->decoder_session->Run(
        Ort::RunOptions{nullptr}, input_names.data(), input_tensors.data(),
        input_tensors.size(), output_names.data(), output_names.size());
    const auto decode_end = std::chrono::steady_clock::now();

    state.seconds_per_frame =
        std::chrono::duration<double>(decode_end - decode_start).count() /
        static_cast<double>(ctx_frames);

    if (output_tensors.empty() || !output_tensors.front().IsTensor()) {
        return false;
    }

    const auto audio_shape = output_tensors.front().GetTensorTypeAndShapeInfo().GetShape();
    const int64_t audio_len = audio_shape[audio_shape.size() - 1];
    const auto audio_values = tensor_as_floats(output_tensors.front());

    const int64_t offset = std::min(audio_len, (start_frame - ctx_start) * this->hop_length);
    const int64_t count = std::min(audio_len - offset, (end - start_frame) * this->hop_length);
    state.chunk_samples.assign(audio_values.data() + offset, audio_values.data() + offset + count);

    if (!state.started) {
        state.started = true;
        state.start_time = decode_end;
    }
    state.audio_seconds += static_cast<double>(count) / static_cast<double>(this->sample_rate);

    end_frame = end;
    return true;
}

}