import torch
import torch.nn as nn
import torch.nn.functional as F


class M2CAMIL(nn.Module):
    def __init__(
        self,
        in_dim,
        slide_in_dim,
        n_classes,
        dropout,
        act,
        clinical_out_dim,
    ):
        super().__init__()
        self.L = 512
        self.D = 128

        self.feature = [nn.Linear(in_dim, 512)]
        if act.lower() == "gelu":
            self.feature += [nn.GELU()]
        else:
            self.feature += [nn.ReLU()]
        if dropout:
            self.feature += [nn.Dropout(0.25)]
        self.feature = nn.Sequential(*self.feature)

        self.k_feature = [nn.Linear(in_dim, 512)]
        if act.lower() == "gelu":
            self.k_feature += [nn.GELU()]
        else:
            self.k_feature += [nn.ReLU()]
        if dropout:
            self.k_feature += [nn.Dropout(0.25)]
        self.k_feature = nn.Sequential(*self.k_feature)

        self.slide_feature = [nn.Linear(in_dim, 512)]
        if act.lower() == "gelu":
            self.slide_feature += [nn.GELU()]
        else:
            self.slide_feature += [nn.ReLU()]
        if dropout:
            self.slide_feature += [nn.Dropout(0.25)]
        self.slide_feature = nn.Sequential(*self.slide_feature)

        self.ks_feature = [nn.Linear(slide_in_dim, 512)]
        if act.lower() == "gelu":
            self.ks_feature += [nn.GELU()]
        else:
            self.ks_feature += [nn.ReLU()]
        if dropout:
            self.ks_feature += [nn.Dropout(0.25)]
        self.ks_feature = nn.Sequential(*self.ks_feature)

        self.clinical_in_dim = 7
        self.clinical_out_dim = clinical_out_dim
        self.clinical_feature_projector = nn.Sequential(
            nn.Linear(self.clinical_in_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, self.clinical_out_dim),
        )

        self.attention_V = nn.Sequential(nn.Linear(self.L, self.D), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(self.L, self.D), nn.Sigmoid())
        self.attention_S = nn.Sequential(nn.Linear(self.L, self.D), nn.Tanh())
        self.attention_Vk = nn.Sequential(nn.Linear(self.L, self.D), nn.Tanh())
        self.attention_Uk = nn.Sequential(nn.Linear(self.L, self.D), nn.Sigmoid())
        self.attention_Sk = nn.Sequential(nn.Linear(self.L, self.D), nn.Tanh())

        self.classifier = nn.Sequential(
            nn.Linear(self.L + self.clinical_out_dim, n_classes)
        )
        self.w_he_att = nn.Parameter(torch.tensor(1.0))
        self.w_ki67_feat = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        x,
        s,
        k,
        ks,
        clinical,
        return_attention=False,
    ):
        feature = self.feature(x).squeeze()
        slide_feature = self.slide_feature(s)
        k_feature = self.k_feature(k)
        ks_feature = self.ks_feature(ks)

        M_clinical = self.clinical_feature_projector(clinical)

        A_V = self.attention_V(feature)
        A_U = self.attention_U(feature)
        A_S = self.attention_S(slide_feature)
        A_he = torch.mm(A_V * A_U, A_S.transpose(0, 1))
        A_he = F.softmax(A_he.transpose(0, 1), dim=1)
        M_he = torch.mm(A_he, feature)

        Ak_V = self.attention_Vk(k_feature)
        Ak_U = self.attention_Uk(k_feature)
        Ak_S = self.attention_Sk(ks_feature)
        A_ki67 = torch.mm(Ak_V * Ak_U, Ak_S.transpose(0, 1))
        A_ki67 = F.softmax(A_ki67.transpose(0, 1), dim=1)
        M_ki67 = torch.mm(A_ki67, k_feature)

        M_fused_img = self.w_he_att * M_he + self.w_ki67_feat * M_ki67
        M_final = torch.cat([M_fused_img, M_clinical], dim=1)

        logits = self.classifier(M_final)
        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.topk(logits, 1, dim=1)[1]

        if return_attention:
            attention_dict = {
                "HE": A_he,
                "KI67": A_ki67,
                "HE_feature": M_he,
                "KI67_feature": M_ki67,
                "Fusion_feature": M_fused_img,
            }
            return logits, Y_prob, Y_hat, attention_dict, {}

        return logits, Y_prob, Y_hat, None, {}

